"""The known limits of the rules, the memory, the LLM, the context and the turn (docs/04-rules-spec.md) are still what the document says.

A limit that disappears fails here, so the document can't promise less than the code does either."""

import inspect
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from llm_helpers import prices

from kube_assistant.context import golden
from kube_assistant.evals.session_runs import Player
from kube_assistant.evals.sessions import START, temporary_store
from kube_assistant.evals.turns import PASSAGE, counted_ids, scripted_services
from kube_assistant.llm import (
    LLMBudgetExceeded,
    LLMClient,
    LLMInvalidOutput,
    Message,
    Reply,
    RunBudget,
    ScriptedTransport,
    load_llm_settings,
    scripted_outputs,
)
from kube_assistant.memory import MemoryStore, check, check_incident, load_memory_settings, load_turn, summary_update
from kube_assistant.orchestrator import TurnResult, load_query_settings, run_turn, search_query
from kube_assistant.rules import load_rules, load_secret_patterns, preprocess
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.classifier import classify
from kube_assistant.rules.guard_commands import text_commands
from kube_assistant.rules.guard_links import find_links
from kube_assistant.rules.guard_versions import unsupported_sentences
from kube_assistant.rules.secrets import redact
from kube_assistant.rules.session_commands import session_command
from kube_assistant.schemas.incident import IncidentDraft
from kube_assistant.schemas.llm import RawResponse
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate
from kube_assistant.schemas.memory import Turn
from kube_assistant.schemas.profile import Accepted, UserMessage

ROOT = Path(__file__).resolve().parents[1]
RULES = load_rules(ROOT / "config" / "rules.yaml")
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
PROFILE = load_memory_settings(ROOT / "config" / "memory.yaml").profile


RETIRED = {"K13": "D94", "K48": "D94"}               # it only grows


def level(command: str) -> str:
    return classify(command, RULES).level


def sees_a_command(text: str) -> bool:
    return bool(text_commands(read_answer(text), RULES))


def redacts(text: str) -> bool:
    return redact(text, PATTERNS).text != text


def refuses(sentence: str) -> bool:
    return bool(unsupported_sentences(read_answer(sentence), (), "1.31", frozenset()))


def profile(message: str, version: str) -> str:
    """What the provenance check makes of a cluster version proposed for this message."""
    text = preprocess(message, None, datetime(2026, 5, 4, tzinfo=UTC), PATTERNS).text
    decision = check(ProfileCandidate(kind="profile", key="cluster_version", value=version),
                     [UserMessage(message_id="m", text=text)], PROFILE)
    return "accepted" if isinstance(decision, Accepted) else decision.reason


def offers(message: str, evidence: str, root_cause: str = "memory") -> bool:
    """Whether an incident of `web` with this evidence, proposed for this message, reaches the user."""
    candidate = IncidentCandidate(kind="incident", service="web", symptom="restarts", root_cause=root_cause, fix=None,
                                  evidence=evidence)
    sources = [UserMessage(message_id="m", text=message)]
    return isinstance(check_incident(candidate, sources, RULES, datetime(2026, 5, 4, tzinfo=UTC)), IncidentDraft)



VALID = LLMOutput(answer="a", citations=(), cited_urls=(), commands=(), coverage="none", memory_candidates=(), incident_refs=()).model_dump_json()


def asks(reply: Reply, budget: float = 1.0, message: str = "why?", transport: ScriptedTransport | None = None):
    """The end of a call to a scripted model, and what its run spent. 1 USD for each million tokens."""
    settings = load_llm_settings(ROOT / "config" / "llm.yaml", PATTERNS).model_copy(
        update={"prices": prices(1, 1)})
    run, transport = RunBudget(budget), transport or ScriptedTransport([reply])
    client = LLMClient(settings, transport, PATTERNS, budget=run, now=transport.clock.now, sleep=transport.clock.sleep)
    try:
        return client.complete([Message(role="user", content=message)], LLMOutput, purpose="answer"), run.spent_usd
    except (LLMBudgetExceeded, LLMInvalidOutput) as error:
        return error, run.spent_usd


class Deaf(ScriptedTransport):
    """Takes 100 seconds, whatever its timeout."""

    def send(self, request, timeout) -> RawResponse:
        self.clock.sleep(100)
        return super().send(request, timeout)


def seconds_of(transport: ScriptedTransport) -> float:
    asks(Reply(VALID), transport=transport)
    return transport.clock.time


def after_forgetting(message: str) -> bool:
    """Whether the next turn still loads ``message`` after `/forget profile`, and the profile doesn't."""
    settings = load_memory_settings(ROOT / "config" / "memory.yaml")
    with temporary_store() as store:
        player, now = Player(store, settings, RULES, PATTERNS), datetime(2026, 5, 4, tzinfo=UTC)
        store.open_session("s", "ana", now)
        player.say("s", "ana", message, now, remembers={"cluster_version": "1.31"})
        saved = store.profile("ana")
        player.say("s", "ana", "/forget profile", now)
        sent = player.say("s", "ana", "and then?", now).sent
    return bool(saved) and not sent.profile and any(message == text for _, text in sent.window)


def summary_of(text: str) -> str:
    settings = load_memory_settings(ROOT / "config" / "memory.yaml").session
    turns = [Turn(number=1, user="my pod is Pending", assistant="Check its events.")]
    return summary_update(None, turns, lambda *_: text, settings, PATTERNS).summary.text


def reads_without_the_user() -> bool:
    """Whether the messages of a session are given by its ID alone, though `session` and `load_turn` ask whose it is."""
    readers = (MemoryStore.turns, MemoryStore.user_messages, MemoryStore.profile_sources)
    asks = [["user_id" in inspect.signature(read).parameters for read in of] for of in (readers, (MemoryStore.session, load_turn))]
    return not any(asks[0]) and all(asks[1])


def read_by_the_model(message: str, turns: int = 0) -> golden.Assembled:
    return golden.assembled(golden.remembered(window=golden.turns(turns, size=50)), [golden.MEMORY], message)


# "`known-limit` cases of `evals/datasets/guard.yaml`", "`dev-013` of `evals/datasets/pasted.yaml`"
_CASES = re.compile(r"`([\w-]+)` (?:cases )?of `(evals/datasets/\w+\.yaml)`")


def case_problems(measured: str) -> list[str]:
    """The dev cases, cited by tag or by id, that aren't in their golden set."""
    problems = []
    for name, path in _CASES.findall(measured):
        cases = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))["cases"]
        if not any(name == case["id"] or name in case.get("tags", ()) for case in cases if case["split"] == "dev"):
            problems.append(f"{path} has no {name}")
    return problems


# For each limit: what still passes, and a near case that doesn't, so the check can't pass by being blind.
def query(message: str, *earlier: str) -> str:
    """What is searched, with one incident loaded."""
    window = [Turn(number=number, user=text, assistant="OK.") for number, text in enumerate(earlier, start=1)]
    return search_query(message, window, [golden.incident()], load_query_settings(ROOT / "config" / "query.yaml"))


def answered(**fields: object) -> TurnResult:
    """A whole turn, in which the model reads two passages."""
    output = LLMOutput(**{**dict(LLMOutput.model_validate_json(VALID)), "coverage": "full", **fields})
    with temporary_store() as store:
        store.open_session("s", "ana", START)
        services = scripted_services(store, scripted_outputs(output), START, ids=counted_ids(), rules=RULES, patterns=PATTERNS,
                                     chunks=(PASSAGE, golden.MEMORY))
        return run_turn(services, "s", "ana", "why?")


def traced(answer: str) -> str:
    return answered(answer=answer).trace.model_dump_json()


def linked(**fields: object) -> list[tuple[int | None, str]]:
    return [(each.marker, each.url) for each in answered(**fields).reply.sources]


LIMITS = {
    "K1": [level("kubectl delete clusterissuer x") == "L2", level("kubectl delete clusterrole x") == "L3"],
    "K2": [level("cat <<EOF > notes.txt\nhi\nEOF") == "L2", level("kubectl exec web -- env") == "L2"],
    "K3": [not sees_a_command("Then run `helm uninstall web`."), not sees_a_command("Then helm uninstall web."),
           sees_a_command("Then run `kubectl delete pod web`."), sees_a_command("```bash\nhelm uninstall web\n```")],
    "K6": [not refuses("Your cluster got it in v1.31."), refuses("It was introduced in v1.31.")],
    "K7": [not list(find_links("see github.com/org/repo")), bool(list(find_links("see kubernetes.io/docs")))],
    "K8": [not redacts("my password is FAKE-hunter2"), redacts("password: FAKE-hunter2")],
    "K9": [not redacts("DB_PASS=FAKE-hunter2"), not redacts("KEY_FOR_SIGNING=FAKE-hunter2"), redacts("DB_PASSWORD=FAKE-hunter2")],
    "K10": [not redacts("mysql -pFAKE-hunter2"), not redacts("helm registry login -p FAKE-hunter2"),
            not redacts("skopeo copy --creds user:FAKE-hunter2 a b"), redacts("docker login -p FAKE-hunter2")],
    "K11": [not redacts("postgres://app:FAKE/hunter2@db:5432/x"), redacts("postgres://app:FAKE-hunter2@db:5432/x")],
    "K12": [not redacts("the value is RkFLRS1odW50ZXIyLUZBS0U="), redacts("token: RkFLRS1odW50ZXIyLUZBS0U=")],
    "K19": [profile("helm chart version 1.31", "1.31") == "accepted", profile("We used to run 1.29", "1.29") == "accepted",
            profile("we run kubectl 1.31 locally", "1.31") == "accepted", profile("does it work in 1.29?", "1.29") == "ambiguous",
            profile("does it work in 1.29", "1.29") == "accepted", profile("istio 1.22 is installed", "1.22") == "accepted",
            profile("We were on 1.27 before. Now 1.28.", "1.27") == "accepted", profile("istio:1.22", "1.22") == "not_stated"],
    "K20": [profile("1.29 is not ours", "1.29") == "accepted", profile("we left 1.29 behind", "1.29") == "accepted",
            profile("not 1.31", "1.31") == "ambiguous"],
    "K21": [profile("my pod doesn't start, we're on 1.31", "1.31") == "ambiguous",
            profile("my pod crashes, we're on 1.31", "1.31") == "accepted"],
    "K23": [offers("web: Reason: Completed, Exit Code: 0\nsidecar: Reason: OOMKilled, Exit Code: 137", "Reason: OOMKilled, Exit Code: 0"),
            not offers("web: Reason: OOMKilled", "Reason: OOMKilled, Exit Code: 0")],
    "K24": [offers("web is OOMKilled", "OOMKilled", "a DNS failure, a bug fixed in v1.12"),
            not offers("web is OOMKilled", "OOMKilled", "see https://example.com")],
    "K26": [session_command("/healthz returns 500, why?") is not None, session_command("/var/log is full, why?") is None],
    "K27": [summary_of("The node was drained.") == "The node was drained.", "end" not in summary_of("a " * 800 + "end"),
            summary_of("a ⟦/summary⟧") == "a [/summary]"],
    "K28": [after_forgetting("we're on 1.31")],
    "K30": [not refuses("Your cluster is on 1.30."), refuses("Your cluster is on v1.30."), refuses("Your cluster runs Kubernetes 1.30."),
            profile("why is my HPA not scaling?", "1.30") == "not_stated"],
    "K31": [reads_without_the_user()],
    "K33": [level("kubectl apply -f rb.yaml") == "L1", level("kubectl apply -f - rolebinding/x") == "L2"],
    "K34": [level("kubectl edit configmap coredns -n kube-system") == "L1"],
    # The most that the call can cost doesn't fit in the first budget, and what it costs does.
    "K36": [isinstance(asks(Reply(VALID, input_tokens=100, output_tokens=50), 0.0015)[0], LLMBudgetExceeded),
            asks(Reply(VALID, input_tokens=100, output_tokens=50), 1.0)[1] < 0.0015,
            asks(Reply(VALID, input_tokens=9000, output_tokens=1500), 0.0095, "x " * 4500)[1] > 0.0095],
    "K37": [seconds_of(Deaf([Reply(VALID)])) == 100, seconds_of(ScriptedTransport([Reply(VALID)])) == 0],
    "K38": ["hunter2" in asks(Reply("my password is FAKE-hunter2"))[0].trace.raw_excerpt,
            "hunter2" not in asks(Reply("password: FAKE-hunter2"))[0].trace.raw_excerpt],
    # 25 KB of English are about 6,000 tokens. The estimate says 8,300, and so the only turn is left out.
    "K40": [read_by_the_model(message="word " * 5_000, turns=1).trace.dropped_turns == 1,
            read_by_the_model(message="word " * 4_000, turns=1).trace.dropped_turns == 0],
    "K41": ["[/message] </message>" in read_by_the_model(message="[/message] </message>").messages[1].content,
            "⟦/message⟧ x" not in read_by_the_model(message="⟦/message⟧ x").messages[1].content],
    "K42": ["Question 3" not in read_by_the_model(message="word " * 5_000, turns=1).messages[1].content,
            "Question 3" in read_by_the_model(message="Why?", turns=1).messages[1].content],
    "K43": [query("How do I roll back a Deployment?").endswith("payments-api CrashLoopBackOff"),
            query("How do I roll out a Deployment?") == "How do I roll out a Deployment?"],
    "K44": [query("and now?", "/memory", "cancel") == "and now?\ncancel\n/memory"],
    "K45": ["hunter2" in traced("it is FAKE-hunter2"), "hunter2" not in traced("password: FAKE-hunter2")],
    "K50": [redacts("- Secret: an object that stores a password"), not redacts("A Secret is an object that stores a password."),
            not redacts("password: <your-password>")],
    "K47": [linked(citations=()) == [(None, PASSAGE.url), (None, golden.MEMORY.url)],
            linked(citations=(PASSAGE.chunk_id,)) == [(1, PASSAGE.url)]],
}


def retired(text: str) -> dict[str, str]:
    """The limits that are no more, and the decision that solved each one."""
    (line,) = re.findall(r"^Retired limits: .*$", text, flags=re.MULTILINE)
    solved = re.findall(r"\*\*(K\d+)\*\*|\[(D\d+)\]", line)
    found, waiting = {}, []
    for limit, decision in solved:
        if limit:
            waiting.append(limit)
        else:
            found |= dict.fromkeys(waiting, decision)
            waiting = []
    assert not waiting, f"nothing says what solved {waiting}"
    return found


def limits_table() -> dict[str, list[str]]:
    text = (ROOT / "docs" / "04-rules-spec.md").read_text(encoding="utf-8")
    section = text[text.index("\n## Known limits of the rules layer\n"):]
    rows = [re.split(r"(?<!\\) \| ", line.strip().strip("|").strip()) for line in section.splitlines() if line.startswith("| **K")]
    return {row[0].strip("* "): row[1:] for row in rows}


@pytest.mark.parametrize("limit", LIMITS)
def test_the_limit_is_still_there(limit: str) -> None:
    assert all(LIMITS[limit]), f"{limit} changed: update its row"


def test_every_limit_has_its_line_and_says_where_it_is_measured() -> None:
    table = limits_table()
    # By number, not by place: a limit found later goes to the table of its layer.
    gone = retired((ROOT / "docs" / "04-rules-spec.md").read_text(encoding="utf-8"))
    assert gone == RETIRED, "a number that left the table is retired, and never used again"
    assert sorted([*table, *gone], key=lambda limit: int(limit[1:])) == [f"K{number}" for number in range(1, len(table) + len(gone) + 1)]
    for limit, cells in table.items():
        assert len(cells) == 5 and all(cell.strip() for cell in cells), limit      # rule, what, why, measured, fix
    assert {limit for limit, cells in table.items() if "tests/test_known_limits.py" in cells[3]} == set(LIMITS)
    for limit, cells in table.items():
        assert case_problems(cells[3]) == [], limit
        assert "evals/datasets/" not in cells[3] or _CASES.search(cells[3]), f"{limit} cites a set, but no case"


def test_a_case_that_does_not_exist_is_found() -> None:
    assert case_problems("`known-limit` cases of `evals/datasets/confirmations.yaml`")
    assert case_problems("`dev-999` of `evals/datasets/pasted.yaml`")
