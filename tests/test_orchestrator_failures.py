"""The table of docs/02-architecture.md §3.7, one test for each line (D86): what the user reads, what is written, and what
the trace says. No text of an exception goes anywhere."""

import sqlite3
from pathlib import Path

import pytest
from memory_helpers import SECOND, START, turn
from turn_helpers import DELETE, OOM, VERSION, Conversation, output

from kube_assistant.context import TOO_LARGE_REPLY
from kube_assistant.llm import Fail, Reply, ScriptedTransport
from kube_assistant.memory import Commit
from kube_assistant.orchestrator import TurnResult, failures
from kube_assistant.orchestrator import turn as orchestrator
from kube_assistant.retrieval import ModelUnavailableError, UnusableIndexError
from kube_assistant.rules import NOTHING_TO_CONFIRM, GuardFailure
from kube_assistant.schemas.guard import PendingAction

MARK = "ZEBRA-text-of-the-exception"
ALL_OF_IT = output(memory_candidates=(VERSION, OOM), commands=(DELETE,))


@pytest.fixture
def talk(tmp_path: Path):
    """A conversation in which commands already wait for a confirmation."""
    conversation = Conversation(tmp_path / "memory.db")
    conversation.token = conversation.say("How do I remove it?", output(commands=(DELETE,))).reply.confirmation.token
    yield conversation
    conversation.store.close()


def raises(error: Exception):
    def fail(*_: object, **__: object) -> None:
        raise error
    return fail


def check_aborted(talk: Conversation, before: dict, result: TurnResult, text: str, step: str, kind: str) -> None:
    """A fixed text, one trace, nothing written, and the action that waited has all its turns (D20)."""
    assert result.reply.kind == "fixed" and result.reply.text == text
    assert result.trace.error.model_dump() == {"step": step, "type": kind, "aborted": True}
    assert result.trace.memory_writes is None and result.trace.pending_action is None and talk.written == [result.trace]
    assert talk.rows() == before
    assert MARK not in result.reply.model_dump_json() + result.trace.model_dump_json()
    released = talk.say(f"confirm {talk.token}")
    assert "kubectl delete pod web-1" in released.reply.text        # it still works, without the model


# --- an exception in rules/, or one that is in no line --------------------------------------------------------

@pytest.mark.parametrize("name, step", [("preprocess", "preprocess"), ("guard", "guard")])
@pytest.mark.parametrize("error", [GuardFailure(MARK), RuntimeError(MARK), sqlite3.OperationalError(MARK)], ids=lambda each: type(each).__name__)
def test_rules_fail_and_the_answer_is_withheld(talk: Conversation, monkeypatch, name: str, step: str, error: Exception) -> None:
    before = talk.rows()
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, name, raises(error))
        result = talk.say(f"{MARK}: why?", ALL_OF_IT if name == "guard" else [])
    if name == "preprocess":
        assert result.trace.preprocess is None and result.trace.query is None       # the message was not redacted yet
        check_aborted(talk, before, result, failures.WITHHELD_REPLY, step, type(error).__name__)
    else:
        assert result.trace.query.startswith(MARK)                                  # what the user wrote, redacted
        assert result.trace.error.type == type(error).__name__ and result.trace.error.aborted
        assert result.reply.text == failures.WITHHELD_REPLY and talk.rows() == before


@pytest.mark.parametrize("name, step", [
    ("search_query", "query"), ("version_facts", "version_facts"), ("assemble", "context"), ("check", "memory"),
    ("incident_updates", "memory"), ("summary_update", "summary"), ("answer_reply", "reply"), ("TurnWrite", "memory"),
])
def test_a_bug_anywhere_is_withheld_too(talk: Conversation, monkeypatch, name: str, step: str) -> None:
    before = talk.rows()
    with monkeypatch.context() as patch:
        patch.setattr(orchestrator, name, raises(KeyError(MARK)))
        result = talk.say("we're on 1.31", ALL_OF_IT)
    check_aborted(talk, before, result, failures.WITHHELD_REPLY, step, "KeyError")


# --- the model ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("steps, kind, outcome", [
    ([Fail("timeout")] * 3, "LLMUnavailable", "unavailable"), ([Fail("status", 503)] * 3, "LLMUnavailable", "unavailable"),
    ([Fail("status", 401)], "LLMUnavailable", "unavailable"), ([Fail("status", 403)], "LLMUnavailable", "unavailable"),
    ([Fail("status", 400)], "LLMRejected", "rejected"), ([Fail("quota", 429)], "LLMBudgetExceeded", "budget"),
    ([Fail("spend_limit")], "LLMBudgetExceeded", "budget"), ([Reply("", finish="refusal")], "LLMRejected", "refused"),
])
def test_the_model_does_not_answer(talk: Conversation, steps: list, kind: str, outcome: str) -> None:
    before, result = talk.rows(), talk.say("why?", steps)
    assert result.trace.llm.call.outcome == outcome and result.trace.llm.raw_output is None
    assert len(result.trace.llm.call.attempts) == (0 if steps == [Fail("spend_limit")] else len(steps))
    check_aborted(talk, before, result, failures.UNAVAILABLE_REPLY, "llm", kind)


@pytest.mark.parametrize("raw", [
    Reply(f"{MARK[:5]} kubectl delete ns shop"), Reply(output().model_dump_json(), finish="length"), Reply('{"answer": "drain it"}'),
], ids=["no-json", "cut", "schema"])
def test_the_output_is_not_valid_and_its_text_is_only_in_the_trace(talk: Conversation, raw: Reply) -> None:
    before, result = talk.rows(), talk.say("why?", [raw])
    assert result.trace.llm.call.raw_excerpt == raw.text and raw.text not in result.reply.model_dump_json()
    check_aborted(talk, before, result, failures.INVALID_REPLY, "llm", "LLMInvalidOutput")


# --- the budget of the input ----------------------------------------------------------------------------------

def test_a_message_too_long_never_reaches_the_model(talk: Conversation) -> None:
    before, result = talk.rows(), talk.say("line of a log\n" * 5_000, [])
    assert talk.transport.requests == [] and result.trace.llm is None
    check_aborted(talk, before, result, TOO_LARGE_REPLY, "context", "ContextTooLarge")


# --- the search ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("error, text", [
    (UnusableIndexError(MARK), failures.SEARCH_DOWN_REPLY), (ModelUnavailableError(MARK), failures.SEARCH_DOWN_REPLY),
    (KeyError(MARK), failures.WITHHELD_REPLY), (ValueError(MARK), failures.WITHHELD_REPLY), (OSError(MARK), failures.WITHHELD_REPLY),
], ids=lambda each: type(each).__name__ if isinstance(each, Exception) else "")
def test_the_search_fails_and_it_is_not_taken_for_nothing_found(talk: Conversation, error: Exception, text: str) -> None:
    """Only what ``retrieval/`` says of its index or its model is a search that is down: the rest is a bug, as anywhere."""
    class Broken:
        search = staticmethod(raises(error))

    before, result = talk.rows(), talk.say("why?", [], retriever=Broken())
    assert result.trace.coverage_code is None and talk.transport.requests == []
    check_aborted(talk, before, result, text, "retrieval", type(error).__name__)


# --- the memory can't be read ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["session", "snapshot", "turns", "incidents"])
def test_the_memory_cannot_be_read_and_the_answer_says_so(talk: Conversation, monkeypatch, method: str) -> None:
    talk.say("we're on 1.31", output(memory_candidates=(VERSION,)))
    before = talk.rows()
    with monkeypatch.context() as patch:
        patch.setattr(talk.store, method, raises(sqlite3.OperationalError(MARK)))
        result = talk.say("we're on 1.31, payments-api: OOMKilled", ALL_OF_IT)
    reply = result.reply
    assert reply.text == "Look at the events [1]." and reply.sources and reply.confirmation is None
    assert reply.notices == (failures.MEMORY_NOT_USED, failures.CONFIRMATION_NOT_STORED)
    assert result.trace.error.model_dump() == {"step": "load", "type": "OperationalError", "aborted": False}
    assert result.trace.memory_loaded is None and result.trace.memory_writes is None and talk.rows() == before
    assert "cluster_version" not in talk.sent and "⟦conversation⟧" not in talk.sent
    assert talk.written == [result.trace] and MARK not in result.trace.model_dump_json() + reply.model_dump_json()


@pytest.mark.parametrize("message", ["confirm {token}", "cancel", "/memory", "/forget all", "/end", "/froget"])
@pytest.mark.parametrize("fails", ["read", "write"])
def test_without_the_memory_nothing_is_confirmed_nor_run(talk: Conversation, monkeypatch, message: str, fails: str) -> None:
    """A read that failed says nothing of what waits, so "nothing to confirm" would be false."""
    before = talk.rows()
    with monkeypatch.context() as patch:
        for method in ("session",) if fails == "read" else ("_write", "_erase"):
            patch.setattr(talk.store, method, raises(sqlite3.OperationalError(MARK)))
        result = talk.say(message.format(token=talk.token), [])
    assert result.reply.text == failures.NOT_DONE_REPLY and talk.rows() == before
    assert not result.trace.error.aborted and result.trace.memory_writes is None and talk.written == [result.trace]
    assert "kubectl delete pod web-1" in talk.say(f"confirm {talk.token}").reply.text


# --- the memory can't be written ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["_write", "profile_sources"])
def test_the_turn_cannot_be_written_and_the_answer_says_so(talk: Conversation, monkeypatch, method: str) -> None:
    before = talk.rows()
    with monkeypatch.context() as patch:
        patch.setattr(talk.store, method, raises(sqlite3.OperationalError(MARK)))
        result = talk.say("we're on 1.31, payments-api: OOMKilled", ALL_OF_IT)
    reply = result.reply
    assert reply.text == "Look at the events [1]." and reply.confirmation is None and reply.commands == ()
    assert reply.notices == (failures.NOT_SAVED, failures.CONFIRMATION_NOT_STORED)          # and no "Saved to your profile"
    assert result.trace.error.model_dump() == {"step": "memory", "type": "OperationalError", "aborted": False}
    assert result.trace.memory_writes is None and result.trace.pending_action is None and talk.rows() == before
    # Not queued: the next turn writes only itself.
    talk.say("and then?")
    assert talk.store.profile("ana") == () and len(talk.store.turns("s1", 1, 9)) == 2


def test_another_program_holds_the_database(talk: Conversation) -> None:
    """The same, with a real lock: the reads work in WAL, and the write times out."""
    with sqlite3.connect(talk.path, autocommit=True) as other:
        other.execute("BEGIN IMMEDIATE")
        result = talk.say("why?")
        other.execute("ROLLBACK")
    assert result.reply.notices == (failures.NOT_SAVED,) and result.trace.error.type == "OperationalError"


# --- another tab ---------------------------------------------------------------------------------------------------------

class Meanwhile(ScriptedTransport):
    """Something happens while the model answers."""

    def __init__(self, happens) -> None:
        super().__init__([Reply(output("The secret plan.").model_dump_json())])
        self.happens = happens

    def send(self, request, timeout):
        self.happens()
        return super().send(request, timeout)


def test_another_tab_changed_the_slot_and_nothing_is_shown(talk: Conversation, monkeypatch) -> None:
    def release() -> None:
        state = talk.store.session("s1", "ana", START + SECOND)
        assert talk.store.release(turn(state, f"confirm {talk.token}", START + SECOND, "tab")) is Commit.COMMITTED

    transport = Meanwhile(release)
    monkeypatch.setattr("turn_helpers.ScriptedTransport", lambda _: transport)
    result = talk.say("why?")
    assert "changed in another tab" in result.reply.text and "plan" not in result.reply.text and result.reply.kind == "fixed"
    assert result.trace.memory_writes.commit == Commit.SLOT_CHANGED and result.trace.error is None
    assert [each.user for each in talk.store.turns("s1", 1, 9)] == ["How do I remove it?", f"confirm {talk.token}"]


def test_the_session_ended_while_the_model_answered(talk: Conversation, monkeypatch) -> None:
    transport = Meanwhile(lambda: talk.store.end_session("s1", "ana"))
    monkeypatch.setattr("turn_helpers.ScriptedTransport", lambda _: transport)
    result = talk.say("why?")
    assert "has ended" in result.reply.text and "plan" not in result.reply.text and talk.rows()["messages"] == []


def test_a_confirmation_that_lost_the_race_says_there_is_nothing_to_confirm(talk: Conversation, monkeypatch) -> None:
    release = talk.store.release

    def other_tab_first(write) -> Commit:
        assert release(write.model_copy(update={"user_message_id": "x", "assistant_message_id": "y"})) is Commit.COMMITTED
        return release(write)

    monkeypatch.setattr(talk.store, "release", other_tab_first)
    result = talk.say(f"confirm {talk.token}")
    assert result.reply.text == NOTHING_TO_CONFIRM and result.trace.memory_writes.commit == Commit.SLOT_CHANGED


# --- the summary ------------------------------------------------------------------------------------------------------------

def test_the_summary_fails_and_the_user_reads_nothing_of_it(talk: Conversation) -> None:
    for number in range(6):
        result = talk.say(f"question {number}", summarize=raises(ConnectionError(MARK)))
    assert result.trace.memory_writes.summary.model_dump() == {"status": "stale", "through_turn": 0, "error": "ConnectionError"}
    assert result.reply.notices == () and result.trace.error is None and MARK not in result.trace.model_dump_json()
    assert talk.say("and then?").trace.memory_writes.summary.status == "updated"


# --- the turn that failed takes no turn of the action, and the one that went on does --------------------------------------------

def test_only_a_turn_that_was_written_takes_a_turn_of_the_action(talk: Conversation) -> None:
    def left() -> int:
        slot = talk.store.session("s1", "ana", talk.now).slot
        assert isinstance(slot, PendingAction)
        return slot.turns_left

    talk.say("why?", [Fail("status", 401)])
    talk.say("why?", [Reply("no")])
    assert left() == 3
    talk.say("why?")
    assert left() == 2


def test_the_texts_are_all_different_and_say_nothing_of_the_code() -> None:
    texts = [value for name, value in vars(failures).items() if name.endswith("_REPLY")]
    texts += [each.text for each in (failures.MEMORY_NOT_USED, failures.NOT_SAVED, failures.CONFIRMATION_NOT_STORED)]
    assert len(set(texts)) == len(texts) == 9
    assert not any(word in text.lower() for text in texts for word in ("exception", "error:", "sqlite", "traceback", "llm"))
