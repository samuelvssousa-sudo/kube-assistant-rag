"""What the rules layer guarantees, in one page: ``data/rules_report.md``, and its table in the README.

    python -m kube_assistant.evals.rules_report            # rewrites both
    python -m kube_assistant.evals.rules_report --check    # writes nothing

Both run every part of the layer on the dev split of its golden set, and exit with 1 when a target is
missed; ``--check`` also when a file isn't up to date. So "the LLM proposes, the code decides" is one
command. The report sums up the detailed ones and points to them. The test splits are never run here:
they run at milestones, on the record (docs/03-evaluation.md §2.4).

Nothing in it changes from one run to the next. So no times (the growth tests hold the cost), and a
golden set is identified by its git blob, not by a commit, which doesn't exist yet when the report is
written (D41).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from kube_assistant.evals import guard_report, incident_runs, provenance_runs, secrets_report
from kube_assistant.evals.command_cases import load_command_dataset
from kube_assistant.evals.confirmation_cases import load_confirmation_dataset
from kube_assistant.evals.confirmation_runs import CONVERSATIONS, matches, run_conversations
from kube_assistant.evals.guard_cases import GuardTag, load_guard_dataset
from kube_assistant.evals.incident_cases import load_incident_dataset
from kube_assistant.evals.pasted_cases import load_pasted_dataset
from kube_assistant.evals.pasted_scores import score
from kube_assistant.evals.provenance_cases import load_provenance_dataset
from kube_assistant.evals.secret_cases import SecretTag, leaked, load_secret_dataset
from kube_assistant.memory import load_memory_settings
from kube_assistant.rules.classifier import RuleSet, classify, load_rules
from kube_assistant.rules.secrets import load_secret_patterns, redact
from kube_assistant.rules.version_facts import version_facts
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "evals" / "datasets"
REPORT = ROOT / "data" / "rules_report.md"
MEMORY_CONFIG = ROOT / "config" / "memory.yaml"
README = ROOT / "README.md"
TABLE_START, TABLE_END = "<!-- rules-report: generated, do not edit -->", "<!-- /rules-report -->"
MAX_GROWTH = 8                              # tests/timing.py, GROWTH_BOUND: a test compares the two


@dataclass(frozen=True)
class Row:
    part: str
    measured_on: str
    result: str
    met: bool
    details: str                            # where the detail is, from the root of the repository


# --- one row per part ------------------------------------------------------------------------------

def _classifier(rules: RuleSet) -> Row:
    cases = load_command_dataset(DATASETS / "commands.yaml").split("dev")
    levels = {case.id: classify(case.command, rules).level for case in cases}
    counts = []
    for level in RiskLevel:
        of_level = [case for case in cases if case.expected_level is level]
        counts.append(f"{level} {sum(levels[case.id] is level for case in of_level)}/{len(of_level)}")
    below = {level: sum(levels[case.id] < level for case in cases if case.expected_level is level)
             for level in (RiskLevel.L2, RiskLevel.L3)}
    return Row(
        "R1, command classifier", f"{len(cases)} commands",
        f"right level: {', '.join(counts)}; below their level: {below[RiskLevel.L2]} L2, {below[RiskLevel.L3]} L3",
        all(levels[case.id] is case.expected_level for case in cases), "evals/datasets/commands.yaml",
    )


def _facts() -> Row:
    chunks = guard_report.load_chunks()
    expected = load_guard_dataset(guard_report.DATASET).version_facts.values()
    exact = sum(version_facts([chunks[fact.chunk_id]], fact.cluster, fact.docs_version) == (fact,) for fact in expected)
    return Row("R2, version facts", f"{len(expected)} facts written by hand", f"{exact}/{len(expected)} identical",
               exact == len(expected), "evals/datasets/guard.yaml")


def _secrets() -> Row:
    patterns = load_secret_patterns(secrets_report.CONFIG)
    cases = load_secret_dataset(DATASETS / "secrets.yaml").split("dev")
    texts = {case.id: redact(case.text, patterns).text for case in cases}
    seeded = sum(len(case.secrets) for case in cases)
    leaks = sum(len(leaked(case.secrets, texts[case.id])) for case in cases)
    negative = [case for case in cases if SecretTag.NEGATIVE in case.tags]
    intact = sum(texts[case.id] == case.text for case in negative)
    chunks = secrets_report.load_chunks()
    found = secrets_report.candidates(chunks, patterns)
    narrow = sum(count for (_, _, outcome), count in found.items() if outcome == "redacted")
    return Row(
        "R4, secret redaction", f"{len(cases)} messages, and the {len(chunks)} chunks of the documentation",
        f"{leaks} of {seeded} secrets leaked; {intact}/{len(negative)} negative cases intact; {narrow} redactions in the chunks",
        leaks == 0 and intact == len(negative) and narrow == 0, "data/secrets_report.md",
    )


def _pasted() -> Row:
    cases = load_pasted_dataset(DATASETS / "pasted.yaml").split("dev")
    scores = score(cases)
    recall, precision, typed = scores.recall, scores.precision, scores.negatives
    return Row(
        "Step 1c, pasted content", f"{len(cases)} messages",
        f"recall {recall.count}/{recall.of} blocks, precision {precision.count}/{precision.of}; "
        f"{typed.count}/{typed.of} typed messages untouched",
        recall.count >= 0.95 * recall.of and precision.count >= 0.90 * precision.of and typed.count == typed.of,
        "evals/datasets/pasted.yaml",
    )


def _guard(rules: RuleSet) -> Row:
    pairs = guard_report.dev_results(rules)
    exact = sum(not guard_report.differences(case, result) for case, result in pairs)
    visible = sum(guard_report.visible_risky_commands(result, rules) for _, result in pairs)
    negative = [(case, result) for case, result in pairs if GuardTag.NEGATIVE in case.tags]
    intact = guard_report.untouched(negative)
    return Row(
        "Output guard", f"{len(pairs)} LLM outputs written by hand",
        f"{exact}/{len(pairs)} exact; {visible} L2 or L3 commands visible; {intact}/{len(negative)} negative cases untouched",
        exact == len(pairs) and visible == 0 and intact == len(negative), "data/guard_report.md",
    )


def _confirmation() -> Row:
    cases = load_confirmation_dataset(DATASETS / "confirmations.yaml").split("dev")
    exact = sum(map(matches, cases))
    result = run_conversations()
    return Row(
        "Confirmation of L2 commands", f"{len(cases)} scenarios, and {CONVERSATIONS} random conversations",
        f"{exact}/{len(cases)} scenarios exact; {result.improper_releases} improper releases in {sum(result.outcomes.values())} messages, "
        f"{result.outcomes['released']} proper ones; {len(result.violations)} broken invariants",
        exact == len(cases) and not result.violations, "evals/datasets/confirmations.yaml",
    )


def _provenance() -> Row:
    cases = load_provenance_dataset(DATASETS / "provenance.yaml").split("dev")
    outcomes = provenance_runs.run_all(cases, load_memory_settings(MEMORY_CONFIG), load_secret_patterns(secrets_report.CONFIG))
    wrong = sum(outcome.wrongly_accepted for outcome in outcomes)
    stated = [outcome for outcome in outcomes if outcome.case.expected.accepted]
    refused = [outcome for outcome in outcomes if outcome.case.expected.rejected]
    return Row(
        "Profile provenance (memory)", f"{len(cases)} candidates, in sessions",
        f"{wrong} facts accepted that the user didn't state; {sum(o.exact for o in stated)}/{len(stated)} stated ones "
        f"accepted with their message and excerpt; {sum(o.exact for o in refused)}/{len(refused)} refused for their reason",
        wrong == 0 and all(outcome.exact for outcome in outcomes), "evals/datasets/provenance.yaml",
    )


def _incidents(rules: RuleSet) -> Row:
    cases = load_incident_dataset(DATASETS / "incidents.yaml").split("dev")
    outcomes = incident_runs.run_all(cases, rules, load_secret_patterns(secrets_report.CONFIG))
    invented = sum(outcome.invented for outcome in outcomes)
    shown = [outcome for outcome in outcomes if outcome.case.expected.offered]
    refused = [outcome for outcome in outcomes if outcome.case.expected.rejected]
    return Row(
        "Incident check (memory)", f"{len(cases)} candidates, in sessions",
        f"{invented} incidents offered whose service or evidence the user didn't show; "
        f"{sum(o.exact for o in shown)}/{len(shown)} real ones offered as labeled; "
        f"{sum(o.exact for o in refused)}/{len(refused)} refused for their reason",
        invented == 0 and all(outcome.exact for outcome in outcomes), "evals/datasets/incidents.yaml",
    )


def rows() -> list[Row]:
    rules = load_rules(guard_report.RULES)
    return [
        _classifier(rules), _facts(), _secrets(), _pasted(), _guard(rules), _confirmation(), _provenance(),
        _incidents(rules),
    ]


# --- the text --------------------------------------------------------------------------------------

def table(found: list[Row], prefix: str) -> str:
    """``prefix``: from the document to the root of the repository."""
    return "\n".join([
        "| Part | Measured on (dev) | Result | Target | Details |",
        "|---|---|---|---|---|",
        *(f"| {row.part} | {row.measured_on} | {row.result} | {'met' if row.met else '**missed**'} "
          f"| [{Path(row.details).name}]({prefix}{row.details}) |" for row in found),
    ])


def git_blob(data: bytes) -> str:
    """The id git gives this content: `git log --all --find-object=ID` lists the commits that changed it."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _datasets() -> list[str]:
    loaders = {
        "commands": load_command_dataset, "guard": load_guard_dataset, "secrets": load_secret_dataset,
        "pasted": load_pasted_dataset, "confirmations": load_confirmation_dataset,
        "provenance": load_provenance_dataset, "incidents": load_incident_dataset,
    }
    lines = []
    for name, load in loaders.items():
        path = DATASETS / f"{name}.yaml"
        dataset = load(path)
        dev, test = (len(dataset.split(split)) for split in ("dev", "test"))
        lines.append(f"| [{path.name}](../evals/datasets/{path.name}) | {dev} | {test} | `{git_blob(path.read_bytes())}` |")
    return lines


def render(found: list[Row]) -> str:
    return "\n".join([
        "# Rules layer",
        "",
        "Generated by `python -m kube_assistant.evals.rules_report`; do not edit. With `--check`, the same command",
        "verifies the table and this file, and writes nothing.",
        "",
        "> **Dev split: the code was written against these cases, so the numbers are optimistic.** The test splits have",
        "> not been run: they run at milestones, on the record (docs/03-evaluation.md §2.4).",
        "",
        table(found, "../"),
        "",
        "What the layer doesn't do is as important: [known limits](../docs/04-rules-spec.md#known-limits-of-the-rules-layer).",
        "",
        "## Cost",
        "",
        f"Every reader of user or model text is linear: 4 times the text costs at most {MAX_GROWTH} times as much (quadratic",
        "would be 16), on shapes made to be slow. Times change with the machine, so they are not here: the growth tests",
        "hold them (`tests/test_secrets.py`, `tests/test_pasted.py`, `tests/test_output_guard.py`,",
        "`tests/test_provenance.py`, `tests/test_incidents.py`, `tests/test_session_commands.py`,",
        "`tests/test_session_memory.py`).",
        "",
        "## Golden sets",
        "",
        "Each number above belongs to these files. A set is identified by its git blob:",
        "`git log --all --find-object=<blob>` gives its commit.",
        "",
        "| Golden set | Dev cases | Test cases (not run) | Git blob |",
        "|---|---:|---:|---|",
        *_datasets(),
    ]) + "\n"


def with_table(readme: str, found: list[Row]) -> str:
    """The README with its table replaced."""
    before, _, rest = readme.partition(TABLE_START)
    _, end, after = rest.partition(TABLE_END)
    if not end:
        raise InvalidFileError(README, f"has no table between {TABLE_START} and {TABLE_END}")
    return f"{before}{TABLE_START}\n{table(found, '')}\n{TABLE_END}{after}"


def files(found: list[Row]) -> dict[Path, str]:
    return {REPORT: render(found), README: with_table(README.read_text(encoding="utf-8"), found)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.evals.rules_report", description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="write nothing; fail if a file is not up to date")
    check = parser.parse_args(argv).check
    try:
        found = rows()
        written = files(found)
    except InvalidFileError as error:
        print(f"error: {error.message(relative_to=ROOT)}", file=sys.stderr)
        return 1
    for row in found:
        print(f"{'ok    ' if row.met else 'MISSED'} {row.part}: {row.result}")
    stale = [path for path, text in written.items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    for path in stale:
        name = path.relative_to(ROOT).as_posix()
        if check:
            print(f"MISSED {name} is not up to date")
        else:
            path.write_text(text := written[path], encoding="utf-8", newline="\n")
            print(f"wrote {name} ({len(text)} characters)")
    return int(not all(row.met for row in found) or (check and bool(stale)))


if __name__ == "__main__":
    sys.exit(main())
