"""What the code of ``app/`` may be: it shows, and decides nothing (docs/02-architecture.md D99)."""

import importlib
from pathlib import Path

import pytest
from code_checks import imports, policies

from kube_assistant.orchestrator import run_turn

SOURCE = Path(__file__).resolve().parents[1] / "src" / "kube_assistant"
MODULES = {path.stem: path.read_text(encoding="utf-8") for path in (SOURCE / "app").glob("*.py")}
DRAWN = "golden"                                    # the fixed replies of the golden files: they are what is shown, with its levels
PUBLIC = {"kube_assistant.orchestrator": {"Services", "StartupError", "TurnResult", "build_services", "run_turn"},
          "kube_assistant.llm": {"project_spend", "spend_report"}}
SHARED = ("kube_assistant.app", "kube_assistant.schemas.", "kube_assistant.startup_error", "kube_assistant.golden_files")
FORMS = {"cli": ["the number 3", "the number 2"], "web": ["the number 3"]}      # the folders above the file, and the exit code
BUTTON = 'END_SESSION = "/end"'


@pytest.mark.parametrize("name", sorted(MODULES.keys() - {DRAWN}))
def test_there_is_no_rule(name: str) -> None:
    found = [each for each in policies(MODULES[name]) if not each.startswith("the words ['Cc', 'Cs']")]     # of Unicode
    assert sorted(found) == sorted(FORMS.get(name, []))


def test_it_imports_only_the_door_of_each_package() -> None:
    for name, source in MODULES.items():
        for module, names in imports(source):
            if not module.startswith("kube_assistant") or module.startswith(SHARED):
                continue
            assert module in PUBLIC and set(names) <= PUBLIC[module], f"{name} imports {names} of {module}"
            assert set(names) <= set(importlib.import_module(module).__all__)


def test_only_one_module_uses_the_memory_and_it_only_opens_a_session() -> None:
    users = {name for name, source in MODULES.items() if ".store" in source or "store." in source}
    assert users == {"session", "cli"}                                      # the CLI closes it
    assert MODULES["cli"].count(".store") == 1
    called = {part.split("(")[0] for part in MODULES["session"].split("store.")[1:] if "(" in part.split("\n")[0]}
    assert called == {"purge", "open_session", "session"}


def test_no_command_of_the_session_is_known_here() -> None:
    for name, source in MODULES.items():
        if name != DRAWN:
            source = source.replace(BUTTON, "")             # the one that the button of the page sends, as a message
            assert not [word for word in ("/end", "/forget", "/memory", "confirm ", "cancel") if word in source], name
    assert "run_turn(" in MODULES["session"] and callable(run_turn)
