"""The documents and the code say the same: decisions, paths, names, links and numbers (D40).

Each check is a function that returns the problems it finds. It must find none in the repository, and
find the one that the test next to it plants. The reports are in tests/test_reports.py.
"""

import importlib
import inspect
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest
from timing import GROWTH_BOUND

from kube_assistant.evals import rules_report
from kube_assistant.memory import MemoryStore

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
    "evals/cassettes/": "the first recording of a real provider writes it",
    "evals/reports/*.md": "comes with the eval runner",
    "evals/reports/ablation.md": "v0.5",
    "evals/reports/v0.1.md": "v0.1",
    "evals/test_runs.jsonl": "the first test run writes it",
}
NOT_IN_GIT = {"data/traces/", "data/user_hash.salt", "data/llm_spend.jsonl", "data/experiments/", "data/index/", "data/snapshot/files/"}
PACKAGES = ("rules", "schemas", "evals", "ingestion", "retrieval", "memory", "llm", "context", "orchestrator")          # `rules/x.py` is short for src/kube_assistant/...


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

_PATH = re.compile(r"`((?:src|rules|memory|schemas|config|evals|data|scripts|tests|docs|ingestion|retrieval|llm|context|orchestrator|prompts)/[\w./*-]+)`")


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

_MODULE_THEN_NAMES = re.compile(r"`((?:rules|memory)/\w+)\.py`(?:,| \(|:)\s?((?:`[^`]+`(?:, | and )?)+)")
_NAME_THEN_MODULE = re.compile(r"`(\w+)(?:\([^`]*)?` \(`((?:rules|memory)/\w+)\.py`\)")
_CALL = re.compile(r"^(\w+)\(([\w, *]*)\)(?: -> (\w+))?$")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# `history_claim_supported`, `CommandGate`: a name of code, wherever the document puts it.
_CODE_NAME = re.compile(r"`((?:[a-z]+_[a-z_0-9]+|[A-Z][a-z]+[A-Z]\w+))(?:\([^`]*)?`")
CODE_WORDS = set(re.findall(r"\w+", "\n".join(text for name, text in CODE.items() if name.startswith(("src/", "config/")))))
CODE_WORDS |= {name for text in CODE.values() for name in re.findall(r"^def (test_\w+)\(", text, flags=re.MULTILINE)}
NOT_OURS = {
    "ClusterIssuer", "SecretAccessKey", "aws_secret_access_key", "github_pat_",         # of Kubernetes and the clouds
    "inc_0003", "save_profile",                                                         # an example of an ID, and a name not chosen
}
MODULES = sorted(f"{package}/{path.stem}" for package in ("rules", "memory")
                 for path in (ROOT / "src" / "kube_assistant" / package).glob("[a-z]*.py"))


def _module(name: str) -> object:
    return importlib.import_module(f"kube_assistant.{name.replace('/', '.')}")


def _functions(name: str) -> list[object]:
    """What is called so in the two layers: a function, or a method of the store without its ``self``."""
    found = [vars(_module(module))[name] for module in MODULES if name in vars(_module(module))]
    return found or [getattr(MemoryStore(None), name)] if found or hasattr(MemoryStore, name) else []


def cited_names(text: str) -> set[tuple[str, str]]:
    """(module, name) where a document says in which module of rules/ or memory/ a name is. A method is of its class."""
    found = {(module, name) for name, module in _NAME_THEN_MODULE.findall(text)}
    for module, names in _MODULE_THEN_NAMES.findall(text):
        for quoted in re.findall(r"`([^`]+)`", names):
            if name := _IDENTIFIER.match(quoted):
                found.add((module, name[0]))
    return found


def name_problems(text: str) -> list[str]:
    problems = [
        f"{module}.py has no {name}" for module, name in sorted(cited_names(text))
        if module not in MODULES
        or not (hasattr(_module(module), name) or (module == "memory/store" and hasattr(MemoryStore, name)))
    ]
    problems += [f"nothing is called {name}" for name in sorted(set(_CODE_NAME.findall(text)) - CODE_WORDS - NOT_OURS)]
    for quoted in re.findall(r"`([^`]+)`", text):                   # `redact(text, patterns)`: with its arguments
        if not (call := _CALL.match(quoted)):
            continue
        functions = _functions(call[1])
        arguments = [argument.strip() for argument in call[2].split(",")]
        if not functions:
            problems.append(f"nothing in rules/ or memory/ is called {call[1]}")
        elif [argument for argument in arguments if argument != "*"] != list(inspect.signature(functions[0]).parameters):
            problems.append(f"{quoted} is not {call[1]}{inspect.signature(functions[0])}")
    return problems


FIRST_CHECKED = 40                          # the decisions before it name functions that later ones renamed


def _decisions(first: int) -> str:
    return "\n".join(line for line in DOCUMENTS[ARCHITECTURE].splitlines()
                     if (row := DECISION_ROWS.match(line)) and int(row[1]) >= first)


def _about_the_code() -> dict[str, str]:
    architecture = DOCUMENTS[ARCHITECTURE]
    parts = {number: architecture[architecture.index(f"\n## {number}. "):architecture.index(f"\n## {number + 1}. ")]
             for number in (3, 4)}
    return {RULES_SPEC: DOCUMENTS[RULES_SPEC], "architecture, section 3": parts[3], "architecture, section 4": parts[4],
            "architecture, decisions": _decisions(FIRST_CHECKED)}


@pytest.mark.parametrize("text", _about_the_code().values(), ids=_about_the_code().keys())
def test_every_cited_name_exists(text: str) -> None:
    assert cited_names(text) and len(set(_CODE_NAME.findall(text))) > 20, "the check no longer sees the names"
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


@pytest.mark.parametrize("old, new", [
    ("`load_turn` (`memory/turns.py`)", "`load_turn` (`memory/turn.py`)"),
    ("`summary_update` in `memory/summary.py`", "`summary_update_now` in `memory/summary.py`"),
    ("`purge(now)`", "`purge(user, now)`"),
    ("`conflict_reply` (`memory/turns.py`)", "`conflict_reply` (`memory/store.py`)"),
])
def test_a_renamed_function_of_the_memory_is_found(old: str, new: str) -> None:
    text = _decisions(FIRST_CHECKED)
    assert old in text
    assert name_problems(text.replace(old, new)) or path_problems({"a.md": text.replace(old, new)}, planned=())


def test_every_failure_of_the_table_has_its_test() -> None:
    """The table of the architecture, §3.7: a line without a test is only an intention (D86)."""
    section = DOCUMENTS[ARCHITECTURE].partition("\n### 3.7 ")[2].partition("\n## 4. ")[0]
    lines = [line for line in section.partition("| Failure | Detection |")[2].splitlines()[2:] if line.startswith("|")]
    assert len(lines) == 10 and [line[:60] for line in lines if not re.search(r"`test_\w+`", line)] == []


# --- 4. links ----------------------------------------------------------------------------------------

_LINK = re.compile(r"\]\((?!https?:)([^)#\s]*)#([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6} (.+)$", re.MULTILINE)


def _anchor(heading: str) -> str:
    """As GitHub makes it."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def link_problems(documents: Mapping[str, str]) -> list[str]:
    """Links to a section that isn't there."""
    problems = []
    for name, text in documents.items():
        for file, anchor in _LINK.findall(text):
            target = (Path(name).parent / file).as_posix() if file else name
            target = os.path.normpath(target).replace("\\", "/")
            if target not in DOCUMENTS and target not in documents:
                problems.append(f"{name} links to {file}")
            elif anchor not in map(_anchor, _HEADING.findall(documents.get(target) or DOCUMENTS[target])):
                problems.append(f"{name} links to {target}#{anchor}")
    return problems


def test_every_linked_section_exists() -> None:
    report = {"data/rules_report.md": (ROOT / "data" / "rules_report.md").read_text(encoding="utf-8")}
    assert link_problems({**DOCUMENTS, **report}) == []


@pytest.mark.parametrize("text", ["[a](docs/04-rules-spec.md#known-limits-of-the-memory)", "[a](#nothing)", "[a](docs/06-x.md#a)"])
def test_a_wrong_link_is_found(text: str) -> None:
    assert link_problems({"a.md": text})


# --- 5. numbers --------------------------------------------------------------------------------------

# D40: the sizes and the results of the two layers are only in the generated reports.
_COUNT = re.compile(
    r"\b\d[\d,]* (?:dev|test) (?:cases|scenarios|messages|commands)\b|\b\d+ dev and \d+ test\b"
    r"|\ball \d+ labels\b|\b\d+ negative cases\b|\b\d+/\d+ (?:exact|identical|match)", re.IGNORECASE)


def number_problems(documents: Mapping[str, str]) -> list[str]:
    problems = []
    for name, text in documents.items():
        prose = text
        for start, end in rules_report.MARKS.values():
            prose = re.sub(rf"{start}.*?{end}", "", prose, flags=re.DOTALL)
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
