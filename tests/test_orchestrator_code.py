"""What the code of ``orchestrator/`` may be: it calls the other modules, in the order of §3, and has no rule of its own
(docs/02-architecture.md §2, D84, D88)."""

import ast
import importlib
import re
from pathlib import Path

import pytest

from kube_assistant import memory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "kube_assistant"
MODULES = {path.stem: path.read_text(encoding="utf-8") for path in (SOURCE / "orchestrator").glob("*.py")}
A_TURN = ("turn", "query", "reply", "failures")         # what runs in a turn: the others are the start and the trace
PACKAGES = ("rules", "memory", "retrieval", "context", "llm")
SHARED = ("kube_assistant.schemas.", "kube_assistant.orchestrator", "kube_assistant.prompts", "kube_assistant.strict_model",
          "kube_assistant.startup_error",          "kube_assistant.yaml_files")


def imports(source: str) -> list[tuple[str, tuple[str, ...]]]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            found.append((node.module or "", tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found += [(alias.name, ()) for alias in node.names]
    return found


def policies(source: str) -> list[str]:
    """What looks like a rule: a regex, a number, a list of words, a risk level."""
    found = [f"imports {name}" for name, names in imports(source) if name in ("re", "regex") or "RiskLevel" in names]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value not in (0, 1):
            found.append(f"the number {node.value}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"L[0-3]", node.value):
            found.append(f"the level {node.value}")
        if isinstance(node, (ast.List, ast.Set, ast.Tuple)) and len(node.elts) > 1 and all(
            isinstance(each, ast.Constant) and isinstance(each.value, str) for each in node.elts
        ):
            found.append(f"the words {[each.value for each in node.elts]}")
    return found


@pytest.mark.parametrize("name", A_TURN)
def test_there_is_no_rule_in_a_turn(name: str) -> None:
    assert policies(MODULES[name]) == []


@pytest.mark.parametrize("planted", [
    "import re", "LIMIT = 5", "SHARE = 0.35", 'CUES = ("again", "same")', 'if level == "L2": pass',
    "from kube_assistant.schemas.risk import RiskLevel",
])
def test_a_planted_rule_is_found(planted: str) -> None:
    assert len(policies(planted)) == 1


def test_no_module_of_it_has_a_regex() -> None:
    assert [name for name, source in MODULES.items() for module, _ in imports(source) if module == "re"] == []


def test_it_uses_only_the_public_api_of_each_package() -> None:
    for name, source in MODULES.items():
        for module, names in imports(source):
            if not module.startswith("kube_assistant") or module.startswith(SHARED):
                continue
            package = module.removeprefix("kube_assistant.")
            assert package in PACKAGES, f"{name} imports {module}"
            assert set(names) <= set(importlib.import_module(module).__all__), f"{name} imports {names} of {package}"
        assert not re.search(r"\b_db\b|store\._", source), name


def test_only_the_interfaces_and_the_evaluation_import_it() -> None:
    users = {path.relative_to(SOURCE).parts[0] for path in SOURCE.rglob("*.py")
             if any(module.startswith("kube_assistant.orchestrator") for module, _ in imports(path.read_text(encoding="utf-8")))}
    assert users <= {"orchestrator", "evals", "app"}


# --- the API of memory/ ---------------------------------------------------------------------------------------

def test_the_public_api_of_the_memory_is_what_a_turn_needs_and_nothing_else() -> None:
    used = {each for source in MODULES.values() for module, names in imports(source) if module == "kube_assistant.memory"
            for each in names}
    assert set(memory.__all__) == used


def test_every_name_in_the_docstring_of_the_memory_exists() -> None:
    names = [name for name in re.findall(r"``([\w.]+)``", memory.__doc__) if name != "__all__"]
    assert {"MemoryStore.session", "load_turn", "conflict_reply"} <= set(names)
    for name in names:
        first, *rest = name.split(".")
        assert first in memory.__all__, name
        assert not rest or callable(getattr(getattr(memory, first), *rest)), name
    assert set(memory.__all__) - {"MemorySettings"} <= {name.split(".")[0] for name in names}


# --- the order of the steps --------------------------------------------------------------------------------------

def test_the_steps_are_in_the_order_of_the_documents() -> None:
    """The functions of ``turn.py`` are written in the order in which a turn runs them."""
    body = MODULES["turn"][MODULES["turn"].index("class _Turn"):]
    order = ["store.session(", "= preprocess(", "store.run_command(", "store.commit_turn)(", "= load_turn(", "= search_query(",
             "retriever.search(", "= version_facts(", "= assemble(", "= guard(", "[check(", "[check_incident(",
             "= profile_updates(", "= incident_updates(", "= summary_update(", "= answer_reply(", "store.commit_turn(write)"]
    places = [body.index(name) for name in order]
    assert places == sorted(places)
    steps = re.findall(r"^\* \*\*(Step \d|The write)", memory.__doc__, flags=re.MULTILINE)
    assert steps == ["Step 1", "Step 2", "Step 3", "Step 8", "Step 9", "The write"]


# --- the harness is gone (D88) --------------------------------------------------------------------------------------

def test_there_is_one_way_to_play_a_turn() -> None:
    assert not (SOURCE / "evals" / "memory_harness.py").exists()
    sources = {path: path.read_text(encoding="utf-8") for folder in ("src", "tests") for path in (ROOT / folder).rglob("*.py")}
    importers = [path.name for path, source in sources.items() for module, names in imports(source)
                 if "memory_harness" in module or "memory_harness" in names]
    assert importers == []
    callers = {path.name for path, source in sources.items() if re.search(r"(?<!def )(?<!`)\brun_turn\(", source)
               and path.is_relative_to(SOURCE)}
    assert callers == {"turns.py", "real_turns.py"}     # of the evaluation: with a scripted model, and with the real one
