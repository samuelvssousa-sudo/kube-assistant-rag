"""The session that the interfaces share, and the terminal (docs/02-architecture.md D95, D97). The model is scripted."""

import io
import shutil
import sqlite3
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, RULES, START
from turn_helpers import DELETE, output

from kube_assistant.app import cli, session
from kube_assistant.app.session import AppSession
from kube_assistant.evals.turns import counted_ids, scripted_services
from kube_assistant.llm import Fail, Reply, ScriptedTransport
from kube_assistant.memory import MemoryStore
from kube_assistant.orchestrator import StartupError
from kube_assistant.schemas.llm_output import LLMOutput

ROOT = Path(__file__).resolve().parents[1]


class Terminal:
    """``run`` types these lines, and then the input ends."""

    def __init__(self, path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
        self.path, self.monkeypatch, self.capsys = path, monkeypatch, capsys
        self.runs = 0

    def run(self, *lines: str, model: tuple[LLMOutput | Fail, ...] = (), arguments: tuple[str, ...] = ()) -> str:
        self.transport = ScriptedTransport([each if isinstance(each, Fail) else Reply(each.model_dump_json()) for each in model])
        store = MemoryStore.open(self.path / "memory.sqlite")
        self.runs += 1
        self.services = scripted_services(store, self.transport, START, ids=counted_ids(self.runs), rules=RULES, patterns=PATTERNS)
        self.monkeypatch.setattr(session, "build_services", lambda root, **_: self.services)
        typed = io.TextIOWrapper(io.BytesIO("".join(f"{line}\n" for line in lines).encode()), encoding="cp1252")
        self.monkeypatch.setattr(sys, "stdin", typed)
        self.code = cli.main(list(arguments), self.path)
        shown = self.capsys.readouterr()
        assert shown.err == "" and self.code == 0
        with pytest.raises(sqlite3.ProgrammingError):               # it closed what it opened
            store.last_turn("s")
        return shown.out

    @property
    def traces(self) -> list:
        return self.services.traces.traces


@pytest.fixture
def terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> Terminal:
    return Terminal(tmp_path, monkeypatch, capsys)


# --- a conversation -------------------------------------------------------------------------------------------

def test_a_conversation_with_a_confirmation_and_a_command(terminal: Terminal) -> None:
    held = output("Delete it [1].", commands=(DELETE,))
    shown = terminal.run("Why does it restart?", "How do I delete web-1?", "confirm 1a00", "/forget all", "exit", model=(output(), held))
    answer, asked, released, forgot, bye = shown.split("\n> ")[1:]
    assert "Look at the events [1]." in answer and "[1] Debug Pods › Events" in answer and "CC BY 4.0" in answer
    assert "confirm 1a00" in asked and "kubectl delete" not in asked
    assert "kubectl delete pod web-1" in released and "nothing to forget" in forgot and bye == "Goodbye.\n"
    assert len(terminal.traces) == 4 and terminal.traces[-1].preprocess.command == "forget_all"        # through run_turn
    assert len(terminal.transport.requests) == 2


def test_a_blank_line_is_no_message_and_accents_arrive(terminal: Terminal) -> None:
    terminal.run("", "   ", "Por que não inicia?", model=(output(),))
    assert [each.query for each in terminal.traces] == ["Por que não inicia?"]


def test_the_end_of_a_session_begins_another(terminal: Terminal) -> None:
    shown = terminal.run("Why?", "/end", "And now?", model=(output(), output()))
    assert shown.count(session.NEW_SESSION) == 1 and "This session has ended." in shown
    first, ended, second = terminal.traces
    assert first.session_id == ended.session_id != second.session_id and second.memory_writes.commit == "committed"
    assert "Why?" not in terminal.transport.requests[1].messages[1].content


def test_a_failure_of_the_model_is_a_text_and_the_chat_goes_on(terminal: Terminal) -> None:
    shown = terminal.run("Why?", "Why?", model=(Fail("status", 400), output()))
    assert "The assistant is unavailable right now." in shown and "Look at the events [1]." in shown


def test_a_text_of_several_lines_is_several_messages(terminal: Terminal) -> None:
    """A known limit of the terminal, K49."""
    terminal.run("What is this?", "State: Waiting", model=(output(), output()))
    assert [each.query is not None for each in terminal.traces] == [True, True]


# --- leaving --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lines", [("exit",), (), ("Why?",)])
def test_it_leaves_without_a_word_of_python(terminal: Terminal, lines: tuple[str, ...]) -> None:
    shown = terminal.run(*lines, model=(output(),))
    assert shown.endswith("Goodbye.\n") and "Traceback" not in shown


@pytest.mark.parametrize("where", ["start", "input", "turn"])
def test_ctrl_c_anywhere(terminal: Terminal, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, where: str) -> None:
    def interrupted(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    if where == "start":
        monkeypatch.setattr(cli, "load", interrupted)
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
        assert cli.main([]) == 0 and capsys.readouterr().out == "\nGoodbye.\n"
        return
    monkeypatch.setattr(*{"input": ("builtins.input",), "turn": (cli, "send")}[where], interrupted)
    assert terminal.run("Why?").endswith("\nGoodbye.\n")


# --- it can't start -------------------------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The real configuration, with no key, no index and no ledger."""
    for folder in ("config", "prompts"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    (tmp_path / "data" / "snapshot").mkdir(parents=True)
    shutil.copy(ROOT / "data" / "snapshot" / "manifest.yaml", tmp_path / "data" / "snapshot")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    return tmp_path


def test_what_is_wrong_is_one_line_and_the_code_is_2(project: Path, capsys: pytest.CaptureFixture) -> None:
    def refused() -> str:
        assert cli.main([], project) == cli.CANT_START
        shown = capsys.readouterr()
        assert shown.out == "" and shown.err.count("\n") == 1 and "Traceback" not in shown.err
        return shown.err

    assert "the key of the LLM is missing" in refused()
    (project / "chaves.env").write_text("OPENAI_API_KEY=sk-fake-0000\n", encoding="utf-8")
    error = refused()
    assert "data/chunks.jsonl" in error and "sk-fake" not in error                  # no index
    (project / "data" / "llm_spend.jsonl").write_text("?\n", encoding="utf-8")
    assert "data/llm_spend.jsonl: line 1" in refused()


def test_a_memory_that_cannot_be_written(terminal: Terminal, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setattr(MemoryStore, "open_session", lambda *_: (_ for _ in ()).throw(sqlite3.OperationalError("secret detail")))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    store = MemoryStore.open(terminal.path / "memory.sqlite")
    made = scripted_services(store, ScriptedTransport([]), START, ids=counted_ids(), rules=RULES, patterns=PATTERNS)
    monkeypatch.setattr(session, "build_services", lambda root, **_: made)
    assert cli.main([]) == 2
    error = capsys.readouterr().err
    assert "the memory can't be written (OperationalError)" in error and "secret detail" not in error


@pytest.mark.parametrize("arguments", [["--user", " "], ["--unknown"]])
def test_a_wrong_argument(arguments: list[str], capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(arguments)
    assert caught.value.code == 2 and "Traceback" not in capsys.readouterr().err


# --- the options ----------------------------------------------------------------------------------------------

def test_debug_has_numbers_and_no_word_of_the_conversation(terminal: Terminal) -> None:
    shown = terminal.run("Why does zebra-service restart?", arguments=("--debug",), model=(output(),))
    (trace,) = terminal.traces
    debug = shown[shown.index(f"trace {trace.trace_id}"):]
    assert " ms: load " in debug and "tokens in" in debug and "US$ 0.0" in debug
    assert "zebra" not in debug and "events" not in debug
    assert "US$" not in terminal.run("Why?", model=(output(),))


def test_debug_of_a_call_that_failed(terminal: Terminal) -> None:
    shown = terminal.run("Why?", arguments=("--debug",), model=(Fail("status", 400),))
    assert "rejected, with no tokens and no cost known" in shown and "error: LLMRejected in llm" in shown


def test_each_user_has_a_memory(terminal: Terminal) -> None:
    said = "We run on 1.31. Why does it restart?"
    fact = {"kind": "profile", "key": "cluster_version", "value": "1.31"}
    terminal.run(said, arguments=("--user", "ana"), model=(output(memory_candidates=(fact,)),))
    assert "1.31" in terminal.run("/memory", arguments=("--user", "ana"))
    assert "Nothing is saved about you" in terminal.run("/memory")


def test_the_spend_calls_nobody_and_needs_no_key(project: Path, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["--spend"], project) == 0
    assert "limit: US$ 9.00, left: US$ 9.000000" in capsys.readouterr().out
    (project / "data" / "llm_spend.jsonl").write_text("?\n", encoding="utf-8")
    assert cli.main(["--spend"], project) == 2 and "line 1" in capsys.readouterr().err


# --- the session ----------------------------------------------------------------------------------------------

@pytest.fixture
def app(tmp_path: Path) -> Iterator[AppSession]:
    with MemoryStore.open(tmp_path / "memory.sqlite", busy_timeout=0.05) as store:
        made = scripted_services(store, ScriptedTransport([]), START, ids=counted_ids(), rules=RULES, patterns=PATTERNS)
        yield session.open_session(session.Shared(made), "ana")


def test_a_session_that_goes_on_is_the_same_object(app: AppSession) -> None:
    assert session.going_on(app) is app
    app.services.store.end_session(app.session_id, "ana")
    after = session.going_on(app)
    assert after.session_id != app.session_id and session.going_on(after) is after


def test_a_memory_that_fails_after_a_turn_ends_nothing(app: AppSession, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_: object) -> None:
        raise sqlite3.OperationalError

    ended = replace(app, session_id="gone")
    monkeypatch.setattr(MemoryStore, "open_session", fails)
    assert session.going_on(ended) is ended
    with pytest.raises(StartupError):
        session.open_session(app.shared, "ana")
    monkeypatch.setattr(MemoryStore, "session", fails)
    assert session.going_on(app) is app


def test_a_file_in_use_does_not_stop_the_start_when_only_the_purge_fails(app: AppSession, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(*_: object) -> None:
        raise sqlite3.OperationalError

    monkeypatch.setattr(MemoryStore, "purge", fails)
    assert session.going_on(session.open_session(app.shared, "ana"))
