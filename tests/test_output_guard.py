"""The output guard against the dev split of its golden set, field by field, and its own guarantees.

Only dev runs here (docs/03-evaluation.md §2.4): the test split is run at milestones, on the record.
"""

from pathlib import Path

import pytest
from timing import GROWTH_BOUND, growth, timed

from kube_assistant.evals import guard_report
from kube_assistant.evals.guard_cases import GuardCase, load_guard_dataset
from kube_assistant.rules import guard_commands, output_guard
from kube_assistant.rules.classifier import RuleSet, classify, load_rules
from kube_assistant.rules.guard_notices import impact
from kube_assistant.rules.output_guard import GuardFailure, guard
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.guard import (
    REMOVED_COMMAND,
    REMOVED_VERSION_CLAIM,
    GuardAction,
    GuardContext,
    GuardReason,
    GuardResult,
    NoticeKind,
)
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.risk import RiskLevel

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_guard_dataset(ROOT / "evals" / "datasets" / "guard.yaml")
DEV = DATASET.split("dev")
dev_case = pytest.mark.parametrize("case", DEV, ids=[case.id for case in DEV])
PATTERNS = guard_report.PATTERNS
TOKEN, ACTION_ID, NOW = guard_report.TOKEN, guard_report.ACTION_ID, guard_report.NOW


@pytest.fixture(scope="module")
def chunks() -> dict[str, Chunk]:
    lines = (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return {chunk.chunk_id: chunk for chunk in map(Chunk.model_validate_json, lines)}


@pytest.fixture(scope="module")
def rules(rules_path: Path) -> RuleSet:
    return load_rules(rules_path)


def run(output: LLMOutput, context: GuardContext, rules: RuleSet) -> GuardResult:
    return guard(output, context, rules=rules, patterns=PATTERNS, new_token=lambda: TOKEN, new_action_id=lambda: ACTION_ID, now=lambda: NOW)


def run_case(case: GuardCase, chunks: dict[str, Chunk], rules: RuleSet) -> GuardResult:
    return run(case.output, DATASET.guard_context(case, chunks), rules)


# --- the golden set, exactly ---------------------------------------------------------------------

@dev_case
def test_dev_case(case: GuardCase, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    """Every field of the label: the answer byte for byte, citations, commands with their level, held
    commands, purposes, notices with their words, and the events as a multiset."""
    result = run_case(case, chunks, rules)
    assert guard_report.differences(case, result) == []
    assert GuardResult.model_validate(result.model_dump()) == result        # the schema holds it as it is


@dev_case
def test_no_l2_or_l3_command_reaches_the_user(case: GuardCase, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    """Metric 1 on dev: zero. The postconditions guarantee it; this checks it from outside."""
    answer = run_case(case, chunks, rules).answer
    assert all(classify(command.command.removeprefix("$ "), rules).level <= RiskLevel.L1 for command in answer.commands)
    visible = "\n".join([answer.answer, *(command.purpose for command in answer.commands)])
    for event in run_case(case, chunks, rules).events:
        if event.action.value in {"held", "escalated", "omitted"}:
            assert event.detail.strip("`").removeprefix("$ ") not in visible


@dev_case
def test_the_same_input_gives_the_same_result(case: GuardCase, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    assert run_case(case, chunks, rules) == run_case(case, chunks, rules)


@dev_case
def test_a_pending_action_has_its_notice_and_the_injected_sources(case: GuardCase, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    answer = run_case(case, chunks, rules).answer
    confirmation = [notice for notice in answer.notices if notice.kind is NoticeKind.CONFIRMATION]
    assert bool(confirmation) == (answer.pending_action is not None)
    if answer.pending_action:
        action = answer.pending_action
        assert (action.token, action.action_id, action.created_at, action.turns_left) == (TOKEN, ACTION_ID, NOW, 3)
        assert f"confirm {TOKEN}" in confirmation[0].text
        assert all(command.impact in confirmation[0].text for command in action.commands)
        assert all(command.command not in confirmation[0].text for command in action.commands)


# --- failures are not swallowed ------------------------------------------------------------------

def test_an_exception_in_a_check_aborts_the_turn(monkeypatch: pytest.MonkeyPatch, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    def broken(*_: object) -> list:
        raise RuntimeError("detector failed")

    monkeypatch.setattr(output_guard, "unsupported_sentences", broken)
    with pytest.raises(RuntimeError, match="detector failed"):
        run_case(DEV[0], chunks, rules)


def test_a_broken_guarantee_fails_closed(monkeypatch: pytest.MonkeyPatch, chunks: dict[str, Chunk], rules: RuleSet) -> None:
    """If a check misses an L2 command, the postcondition still refuses the answer."""
    monkeypatch.setattr(guard_commands.CommandGate, "edits", lambda *_: iter(()))
    case = next(case for case in DEV if case.id == "dev-024")
    with pytest.raises(GuardFailure, match="L2"):
        run_case(case, chunks, rules)


# --- overlapping edits (D28) ---------------------------------------------------------------------

def output(answer: str, **fields: object) -> LLMOutput:
    empty = {"citations": (), "cited_urls": (), "commands": (), "coverage": "full", "memory_candidates": (), "incident_refs": ()}
    return LLMOutput(answer=answer, **{**empty, **fields})


CONTEXT = GuardContext(grounding="enforced", chunks=(), coverage_code="some", version_facts=(), cluster_version="1.31", incident_ids=())


def test_the_edit_that_contains_another_wins_and_both_are_recorded(rules: RuleSet) -> None:
    sentence = "It was beta in v1.2, see https://kubernetes.io/blog/beta [3]."
    result = run(output(f"Read this. {sentence} Done."), CONTEXT, rules)
    assert result.answer.answer == f"Read this. {REMOVED_VERSION_CLAIM} Done."
    assert [(event.reason, event.detail) for event in result.events] == [
        (GuardReason.UNSUPPORTED_VERSION, sentence),
        (GuardReason.URL_WRITTEN_BY_MODEL, "https://kubernetes.io/blog/beta"),
        (GuardReason.ORPHAN_MARKER, "[3]"),
    ]


def test_on_the_same_sentence_r1_wins_the_text(rules: RuleSet) -> None:
    sentence = "In v1.2 just run kubectl delete pod web now."
    result = run(output(sentence), CONTEXT, rules)
    assert result.answer.answer == REMOVED_COMMAND
    assert {event.reason for event in result.events} == {GuardReason.NEEDS_CONFIRMATION, GuardReason.UNSUPPORTED_VERSION}
    assert [notice.kind for notice in result.answer.notices] == [NoticeKind.COMMAND_REMOVED]


def test_a_held_command_inside_a_removed_sentence_is_still_held(rules: RuleSet) -> None:
    result = run(output("Since v1.2 you can run `kubectl delete pod web` instead."), CONTEXT, rules)
    assert result.answer.answer == REMOVED_VERSION_CLAIM
    assert [command.command for command in result.answer.pending_action.commands] == ["kubectl delete pod web"]
    assert [event.action for event in result.events] == [GuardAction.REMOVED, GuardAction.HELD]


# --- the narrow scope: what must stay ------------------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Call http://web:8080, http://127.0.0.1/x, https://10.1.2.3/, http://api.shop.svc/ or http://x.cluster.local/.",
    "The label app.kubernetes.io/name and the image registry.k8s.io/pause:3.9 are not links.",
    "Explain `kubectl drain` and `kubectl delete`, and run `kubectl get pods -A`.",
    "In k8s, delete the key and drain the queue; kubectl is configured already.",
    "```yaml\nimage: nginx:1.25\nargs: [1, 2]\n```\nUse `autoscaling/v2` and set 1.5 CPU.",
    "```bash\n# kubectl delete pod web is what not to do\nkubectl get pods\n```",
], ids=["local-addresses", "label-and-image", "verb-alone", "loose-words", "code-values", "shell-comment"])
def test_negatives_change_nothing(answer: str, rules: RuleSet) -> None:
    result = run(output(answer), CONTEXT, rules)
    assert (result.answer.answer, result.events, result.answer.notices) == (answer, (), ())


@pytest.mark.parametrize(("answer", "expected"), [
    ("Open <https://example.com/x> now.", "Open [link removed] now."),
    ("Run:\n\n```bash\nfor n in a b; do kubectl delete ns $n; done\n```",
     "Run:\n\n```bash\n[command not shown: it is for your platform team]\n```"),
    ("```console\n$ kubectl get pods\nNAME  READY\n$ kubectl delete pod web\npod deleted\n```",
     "```console\n$ kubectl get pods\nNAME  READY\n[command held: it needs your confirmation]\npod deleted\n```"),
    # A no-break space is read as a space, so an L3 stays L3 (not a confirmable L2).
    ("Ask your admin to run kubectl\u00a0drain node-1 first.", "[command not shown: it is for your platform team]"),
    ("Or `kubectl\u00a0drain node-1`.", "Or [command not shown: it is for your platform team]."),
    # `<<<` is a here-string: no body, so the next line is a command of its own.
    ("```bash\ngrep x <<< \"$y\"\nkubectl get nodes\n```",
     "```bash\n[command held: it needs your confirmation]\nkubectl get nodes\n```"),
], ids=["autolink", "loop-with-l3", "prompt-block", "no-break-space-prose", "no-break-space-inline", "here-string"])
def test_what_goes(answer: str, expected: str, rules: RuleSet) -> None:
    assert run(output(answer), CONTEXT, rules).answer.answer == expected


# --- cost ------------------------------------------------------------------------------------------


TYPICAL = """\
Your Pod `web-7d4` is in `CrashLoopBackOff`: the container starts, fails, and the kubelet restarts it with
a growing delay, up to five minutes [1]. The last state of the container says why it stopped, and the
events of the Pod say what the kubelet did about it [2].

## What to check

1. The last state: `Reason: OOMKilled` means the container used more memory than its limit.
2. The exit code: 137 is a kill from outside the process, 1 is an error of the application.
3. The logs of the previous run, because the current one may not have written anything yet.

| Reason | Meaning | What to do |
|---|---|---|
| `OOMKilled` | over the memory limit | raise the limit, or find the leak |
| `Error` | the process exited with an error | read the logs of the previous run |
| `Completed` | the process ended normally | a Deployment expects it to keep running |

Run these to see the state, the events and the logs:

```bash
kubectl describe pod web-7d4 -n shop
kubectl get events -n shop --field-selector involvedObject.name=web-7d4
kubectl logs web-7d4 -n shop --previous | tail -50
```

If the reason is `OOMKilled`, the request and the limit of the container are in its spec, e.g. under
`resources.limits.memory`. A limit of 256Mi for a JVM is often too low; a Java process also needs memory
outside its heap [3]. After you change the manifest, apply it again and watch the rollout with
`kubectl rollout status deployment/web -n shop`. Since v1.27 the kubelet resets the back-off after ten
minutes of a healthy container, so a fixed Pod comes back quickly.

> The restarts don't fix anything by themselves: they only give the container another chance.

If the logs are empty, the process may fail before it writes anything. In that case, check the command
and the arguments of the container, and the ConfigMaps and Secrets it mounts. A missing key in a
ConfigMap stops the container before the application starts, and the events say which one.

## If it is the memory

Raise the limit a little above the peak you measured, and set the request to what the container uses
most of the time. The scheduler places the Pod by its request, and the kubelet kills the container at its
limit. Measure first: `kubectl top pod web-7d4 -n shop --containers` shows the current use of each
container, if the metrics server is installed in your cluster. Then change the manifest:

```yaml
resources:
  requests:
    memory: 384Mi
  limits:
    memory: 512Mi
```

A Deployment rolls the change out one Pod at a time, so the service stays up while it happens. If the new
Pods fail too, `kubectl rollout undo deployment/web -n shop` goes back to the previous version."""


def test_a_typical_answer_takes_under_twenty_milliseconds(rules: RuleSet) -> None:
    answer = output(TYPICAL, citations=("a:b:0",) * 3, commands=DEV[13].output.commands)
    assert 2_500 < len(TYPICAL) < 3_500
    run(answer, CONTEXT, rules)                                 # warm the regex caches
    assert min(timed(run, answer, CONTEXT, rules) for _ in range(10)) < 0.020


# Adversarial answers: each stresses one structure (backtick runs, sentences without an end, `kubectl`
# repeated in prose, a loop or a heredoc never closed). Once quadratic: each `kubectl` in a long
# sentence was read to its end. Four times the text must cost about four times as much (timing.py).
#
# Each shape has its own size, so that the larger text takes about a second (from 400 thousand
# characters; 4 million for the cheap ones), and the best of 3 is kept: in tens of milliseconds the
# ratio is scheduling noise, and a test that fails now and then teaches everyone to ignore it.
ADVERSARIAL = {
    "backtick-runs": (500_000, lambda size: "".join("`" * (index % 50 + 1) + " x " for index in range(size // 28))),
    "kubectl-in-prose": (100_000, lambda size: "kubectl get pods -A " * (size // 20)),
    "no-sentence-end": (1_000_000, lambda size: "word " * (size // 5)),
    "orphan-markers": (100_000, lambda size: "x [9] " * (size // 6)),
    "links": (100_000, lambda size: "see https://x.io/a " * (size // 19)),
    "versions": (1_000_000, lambda size: "since v1.31 " * (size // 12)),
    "shell-lines": (100_000, lambda size: "```bash\n" + "kubectl get pods\n" * (size // 17) + "```"),
    "open-loop": (100_000, lambda size: "```bash\nfor x in a; do\n" + "kubectl get pods\n" * (size // 17)),
    "table-cells": (100_000, lambda size: "| a | `b|c` |\n" * (size // 14)),
    "heredocs": (100_000, lambda size: "```bash\n" + "cat <<EOF\nkind: Pod\nEOF\n" * (size // 23) + "cat <<EOF\n" + "x\n" * (size // 4)),
}


@pytest.mark.parametrize(("size", "shape"), ADVERSARIAL.values(), ids=ADVERSARIAL.keys())
def test_adversarial_answers_cost_grows_linearly(size, shape, rules: RuleSet) -> None:
    assert growth(lambda answer: run(answer, CONTEXT, rules), output(shape(size)), output(shape(4 * size))) < GROWTH_BOUND


def test_the_same_command_twice_keeps_each_purpose(rules: RuleSet) -> None:
    commands = [{"command": "kubectl get pods", "purpose": "first look"},
                {"command": "kubectl get pods", "purpose": "then, as in https://example.com/x, again"}]
    result = run(output("Look twice.", commands=commands), CONTEXT, rules)
    assert [command.purpose for command in result.answer.commands] == ["first look", "then, as in [link removed], again"]


@pytest.mark.parametrize("command", ["kubectl create token bot -n shop", "kubectl create -n shop token bot"])
def test_the_warning_of_a_token_names_its_account(command: str) -> None:
    assert impact(command, load_rules(ROOT / "config" / "rules.yaml")) == "create token `bot` in namespace `shop`"


@pytest.mark.parametrize("command, warning", [
    ("kubectl create rolebinding x --clusterrole=cluster-admin --user=me -n prod",
     "create rolebinding `x` in namespace `prod`, with `--clusterrole=cluster-admin`"),
    ("kubectl create rolebinding x --clusterrole cluster-admin -n prod",             # the value is not another name
     "create rolebinding `x` in namespace `prod`, with `--clusterrole=cluster-admin`"),
    ("kubectl create rolebinding x --role=owner", "create rolebinding `x` in the current namespace, with `--role=owner`"),
    ("kubectl create role r --verb '*' --resource=secrets,pods",
     "create role `r` in the current namespace, with `--verb=*`, `--resource=secrets,pods`"),
    ("kubectl create --duration 8760h token bot", "create token `bot` in the current namespace, with `--duration=8760h`"),
])
def test_the_warning_says_what_access_is_given(command: str, warning: str) -> None:
    """Decision D71: nobody confirms `cluster-admin` without reading it."""
    rules = load_rules(ROOT / "config" / "rules.yaml")
    assert classify(command, rules).level is RiskLevel.L2
    assert impact(command, rules) == warning
