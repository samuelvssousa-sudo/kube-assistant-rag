"""The documents and the code say the same: decisions, paths, names and numbers (D40).

Each check is a function that returns the problems it finds. It must find none in the repository, and
find the one that the test next to it plants. The reports are in tests/test_reports.py.
"""

import importlib
import inspect
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from timing import GROWTH_BOUND

from kube_assistant.evals import rules_report

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE, RULES_SPEC = "docs/02-architecture.md", "docs/04-rules-spec.md"
DOCUMENTS = {
    path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
}
CODE = {
    path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
    for folder in ("src", "config", "evals", "tests", "scripts")
    for path in sorted((ROOT / folder).rglob("*")) if path.suffix in (".py", ".yaml")
}
DECISION_ROWS = re.compile(r"^\| \*\*D(\d+)\*\* \|", re.MULTILINE)

# Written about before they exist, or not in git. Each leaves the list when it stops being true.
PLANNED = {
    "config/settings.yaml": "comes with llm/",
    "evals/reports/*.md": "comes with the eval runner",
    "evals/reports/ablation.md": "v0.5",
    "evals/reports/v0.1.md": "v0.1",
    "evals/test_runs.jsonl": "the first test run writes it",
    "evals/guard_test_runs.jsonl": "the first test run writes it",
}
NOT_IN_GIT = {"data/experiments/", "data/index/", "data/snapshot/files/"}
PACKAGES = ("rules", "schemas", "evals", "ingestion", "retrieval", "memory")          # `rules/x.py` is short for src/kube_assistant/...


# --- 1. decisions ------------------------------------------------------------------------------------

def decision_problems(architecture: str, texts: Mapping[str, str]) -> list[str]:
    numbers = [int(number) for number in DECISION_ROWS.findall(architecture)]
    problems = [] if numbers == list(range(1, len(numbers) + 1)) else [f"not 1, 2, 3...: {numbers}"]
    for name, text in texts.items():
        cited = {int(number) for number in re.findall(r"\bD(\d{1,3})\b", text)}
        problems += [f"{name} cites D{number}" for number in sorted(cited - set(numbers))]
    return problems


def test_every_cited_decision_exists() -> None:
    texts = {name: text for name, text in {**CODE, **DOCUMENTS}.items() if name != "tests/test_documents.py"}
    assert decision_problems(DOCUMENTS[ARCHITECTURE], texts) == []


@pytest.mark.parametrize("architecture, text", [
    ("| **D1** | a |\n| **D2** | b |\n", "see D99"),
    ("| **D1** | a |\n| **D3** | b |\n", ""),
    ("| **D1** | a |\n| **D1** | b |\n", ""),
], ids=["unknown", "gap", "twice"])
def test_a_wrong_decision_is_found(architecture: str, text: str) -> None:
    assert decision_problems(architecture, {"a.py": text})


# --- 2. paths ----------------------------------------------------------------------------------------

_PATH = re.compile(r"`((?:src|rules|schemas|config|evals|data|scripts|tests|docs|ingestion|retrieval)/[\w./*-]+)`")


def _exists(path: str) -> bool:
    if path in NOT_IN_GIT:
        return True
    package = path.partition("/")[0]
    places = [ROOT / path, *([ROOT / "src" / "kube_assistant" / path] if package in PACKAGES else [])]
    return any(place.exists() for place in places) or ("*" in path and any(ROOT.glob(path)))


def path_problems(documents: Mapping[str, str], planned: Iterable[str] = tuple(PLANNED)) -> list[str]:
    cited = {(name, path) for name, text in documents.items() for path in _PATH.findall(text)}
    missing = {(name, path) for name, path in cited if not _exists(path)}
    problems = [f"{name} cites {path}" for name, path in sorted(missing) if path not in planned]
    return problems + [f"{path} is no longer planned" for path in planned if path not in {path for _, path in missing}]


def test_every_cited_path_exists() -> None:
    assert path_problems(DOCUMENTS) == []


@pytest.mark.parametrize("text", [
    "`rules/confirmations.py`", "`config/rule.yaml`", "`evals/datasets/guards.yaml`", "`data/guard-report.md`",
])
def test_a_wrong_path_is_found(text: str) -> None:
    assert path_problems({"a.md": text}, planned=())


def test_a_planned_path_that_now_exists_is_found() -> None:
    assert path_problems({"a.md": "`config/rules.yaml`"}, planned=("config/rules.yaml",))


# --- 3. names ----------------------------------------------------------------------------------------

_MODULE_THEN_NAMES = re.compile(r"`rules/(\w+)\.py`(?:,| \(|:)\s?((?:`[^`]+`(?:, | and )?)+)")
_NAME_THEN_MODULE = re.compile(r"`(\w+)(?:\([^`]*)?` \(`rules/(\w+)\.py`\)")
_CALL = re.compile(r"^(\w+)\(([\w, *]*)\)(?: -> (\w+))?$")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# `history_claim_supported`, `CommandGate`: a name of code, wherever the document puts it.
_CODE_NAME = re.compile(r"`((?:[a-z]+_[a-z_0-9]+|[A-Z][a-z]+[A-Z]\w+))(?:\([^`]*)?`")
CODE_WORDS = set(re.findall(r"\w+", "\n".join(text for name, text in CODE.items() if name.startswith(("src/", "config/")))))
NOT_OURS = {
    "ClusterIssuer", "SecretAccessKey", "aws_secret_access_key", "github_pat_",         # of Kubernetes and the clouds
    "busy_timeout", "latency_ms", "memory_writes",                                      # of memory/ and the trace, not built yet
}
RULES_MODULES = sorted(path.stem for path in (ROOT / "src" / "kube_assistant" / "rules").glob("[a-z]*.py"))


def _module(name: str) -> object:
    return importlib.import_module(f"kube_assistant.rules.{name}")


def cited_names(text: str) -> set[tuple[str, str]]:
    """(module, name) where a document says in which module of rules/ a name is."""
    found = {(module, name) for name, module in _NAME_THEN_MODULE.findall(text)}
    for module, names in _MODULE_THEN_NAMES.findall(text):
        for quoted in re.findall(r"`([^`]+)`", names):
            if name := _IDENTIFIER.match(quoted):
                found.add((module, name[0]))
    return found


def name_problems(text: str) -> list[str]:
    problems = [
        f"rules/{module}.py has no {name}" for module, name in sorted(cited_names(text))
        if module not in RULES_MODULES or not hasattr(_module(module), name)
    ]
    problems += [f"nothing is called {name}" for name in sorted(set(_CODE_NAME.findall(text)) - CODE_WORDS - NOT_OURS)]
    for quoted in re.findall(r"`([^`]+)`", text):                   # `redact(text, patterns)`: with its arguments
        if not (call := _CALL.match(quoted)):
            continue
        functions = [vars(_module(module))[call[1]] for module in RULES_MODULES if call[1] in vars(_module(module))]
        arguments = [argument.strip() for argument in call[2].split(",")]
        if not functions:
            problems.append(f"no module of rules/ has {call[1]}")
        elif [argument for argument in arguments if argument != "*"] != list(inspect.signature(functions[0]).parameters):
            problems.append(f"{quoted} is not {call[1]}{inspect.signature(functions[0])}")
    return problems


def _about_the_rules() -> dict[str, str]:
    architecture = DOCUMENTS[ARCHITECTURE]
    return {RULES_SPEC: DOCUMENTS[RULES_SPEC],
            ARCHITECTURE: architecture[architecture.index("\n## 3. "):architecture.index("\n## 4. ")]}


@pytest.mark.parametrize("text", _about_the_rules().values(), ids=_about_the_rules().keys())
def test_every_cited_name_exists(text: str) -> None:
    assert cited_names(text) and len(set(_CODE_NAME.findall(text))) >= 25, "the check no longer sees the names"
    assert name_problems(text) == []


@pytest.mark.parametrize("old, new", [
    ("`unsupported_sentences`", "`unsupported_claims`"),
    ("`redact(text, patterns)", "`redact(text)"),
    ("`classify(command, rules)`", "`classify_command(command, rules)`"),
    ("`CommandGate`", "`CommandGuard`"),
    ("`cluster_claim_supported`", "`cluster_claim_is_supported`"),
    ("rules/guard_versions.py", "rules/guard_version.py"),
])
def test_a_renamed_function_is_found(old: str, new: str) -> None:
    text = DOCUMENTS[RULES_SPEC]
    assert old in text
    assert name_problems(text.replace(old, new))


# --- 4. numbers --------------------------------------------------------------------------------------

# D40: the sizes and the results of the rules layer are only in the generated reports.
_COUNT = re.compile(
    r"\b\d[\d,]* (?:dev|test) (?:cases|scenarios|messages|commands)\b|\b\d+ dev and \d+ test\b"
    r"|\ball \d+ labels\b|\b\d+ negative cases\b|\b\d+/\d+ (?:exact|identical|match)", re.IGNORECASE)


def number_problems(documents: Mapping[str, str]) -> list[str]:
    problems = []
    for name, text in documents.items():
        prose = re.sub(rf"{rules_report.TABLE_START}.*?{rules_report.TABLE_END}", "", text, flags=re.DOTALL)
        lines = [line for line in prose.splitlines() if not DECISION_ROWS.match(line)]
        problems += [f"{name}: {match}" for line in lines for match in _COUNT.findall(line)]
    return problems


def test_the_documents_leave_the_counts_to_the_report() -> None:
    assert number_problems(DOCUMENTS) == []


@pytest.mark.parametrize("text", ["87 dev and 30 test cases", "matches all 87 labels", "the 22 negative cases", "87/87 match"])
def test_a_count_in_a_document_is_found(text: str) -> None:
    assert number_problems({"a.md": text})


def test_the_report_states_the_bound_that_the_growth_tests_hold() -> None:
    assert rules_report.MAX_GROWTH == GROWTH_BOUND
    timed = {name for name, text in CODE.items() if re.search(r"\) < GROWTH_BOUND$", text, flags=re.MULTILINE)}
    assert timed == set(re.findall(r"tests/test_\w+\.py", rules_report.render([])))
