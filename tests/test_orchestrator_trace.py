"""The trace of a turn (docs/02-architecture.md §3.5, D87): always one line, valid, and with no secret in it."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from turn_helpers import DELETE, VERSION, Conversation, output

from kube_assistant.evals.turns import PASSAGE
from kube_assistant.llm import Fail, Reply, Slow
from kube_assistant.orchestrator import JsonlTraces, TurnTrace, load_salt, record, user_hash
from kube_assistant.schemas.llm_output import ProposedCommand
from kube_assistant.yaml_files import InvalidFileError


@pytest.fixture
def talk(tmp_path: Path):
    conversation = Conversation(tmp_path / "memory.db")
    yield conversation
    conversation.store.close()


def test_every_field_of_a_whole_turn(talk: Conversation) -> None:
    said = output(memory_candidates=(VERSION,), commands=(DELETE,))
    trace = talk.say("we're on 1.31, password=FAKE-hunter2", said).trace
    assert trace.trace_id == "t0-1" and trace.session_id == "s1" and trace.ts == talk.now
    assert trace.preprocess.secrets_redacted and trace.memory_loaded.window_turns == 0
    assert "1.31" in trace.query and [each.chunk_id for each in trace.retrieval] == [PASSAGE.chunk_id]
    assert trace.coverage_code == "some" and trace.context.prompt == "system"
    assert trace.llm.raw_output == said and trace.llm.call.outcome == "ok"
    assert [event.action for event in trace.guard] == ["held"] and trace.pending_action.type == "l2_command"
    assert trace.memory_writes.accepted == ("cluster_version",) and trace.response.confirmation and trace.error is None
    assert TurnTrace.model_validate_json(trace.model_dump_json()) == trace


def test_the_time_of_each_step(talk: Conversation) -> None:
    whole = output().model_dump_json()
    trace = talk.say("why?", [Slow(2.0, Fail("connection")), Slow(1.5, Reply(whole))]).trace
    waited = trace.llm.call.attempts[1].waited_ms
    assert trace.latency_ms["llm"] == trace.latency_ms["total"] == trace.llm.call.latency_ms == 3_500 + waited
    assert set(trace.latency_ms) == {"load", "preprocess", "query", "retrieval", "version_facts", "context", "llm", "guard",
                                     "memory", "summary", "reply", "total"}
    assert set(talk.say("/memory").trace.latency_ms) == {"load", "preprocess", "memory", "total"}


# --- the user --------------------------------------------------------------------------------------------------

def test_the_user_is_a_hash_with_the_salt_of_the_machine(talk: Conversation, tmp_path: Path) -> None:
    trace = talk.say("why?").trace
    assert '"ana"' not in trace.model_dump_json() and trace.user_hash == user_hash("ana", b"test")
    salts = [load_salt(tmp_path / name / "salt") for name in ("one", "two")]
    assert load_salt(tmp_path / "one" / "salt") == salts[0] != salts[1] and len(salts[0]) == 32
    assert user_hash("ana", salts[0]) != user_hash("ana", salts[1]) != user_hash("bruno", salts[1])


@pytest.mark.parametrize("content", ["", "abc", "00" * 16, "not a salt, but as long as one would be, which is 64 in all......"])
def test_a_wrong_salt_is_refused_and_not_replaced(tmp_path: Path, content: str) -> None:
    (tmp_path / "salt").write_text(content, encoding="ascii")
    with pytest.raises(InvalidFileError, match="is not a salt") as caught:
        load_salt(tmp_path / "salt")
    assert (tmp_path / "salt").read_text(encoding="ascii") == content and (not content or content not in str(caught.value))


# --- the secrets -------------------------------------------------------------------------------------------------

def test_a_secret_that_the_model_writes_is_in_no_place(talk: Conversation) -> None:
    """The guard takes it out of the answer (D94), and the trace takes it out of what the model wrote. All the conversations
    of the golden set are searched in test_memory_bytes.py."""
    secret = "password=FAKE-hunter2-7f3a"
    command = ProposedCommand(command=f"kubectl create secret generic a --from-literal={secret}", purpose=secret)
    result = talk.say("why?", output(f"Use {secret}.", commands=(command,), incident_refs=(secret,)))
    assert "FAKE-hunter2" not in result.trace.model_dump_json() and "[REDACTED" in result.trace.llm.raw_output.answer
    assert result.trace.guard and "[REDACTED" in result.reply.text and "FAKE-hunter2" not in result.reply.model_dump_json()
    assert b"FAKE-hunter2" not in b"".join(path.read_bytes() for path in talk.path.parent.glob("memory.db*"))


# --- the sink -------------------------------------------------------------------------------------------------------

def test_one_line_for_each_turn_in_the_file_of_its_day(talk: Conversation, tmp_path: Path) -> None:
    sink = JsonlTraces(tmp_path / "traces")
    said = [talk.say(message, traces=sink) for message in ("why?\nand ␤ how?", "/memory")]
    said.append(talk.say("why?", [Fail("status", 401)], traces=sink))
    (file,) = (tmp_path / "traces").iterdir()
    lines = file.read_bytes().split(b"\n")
    assert file.name == "2026-05-04.jsonl" and lines.pop() == b""
    assert [TurnTrace.model_validate_json(line) for line in lines] == [each.trace for each in said]


def test_the_day_is_of_utc(talk: Conversation, tmp_path: Path) -> None:
    trace = talk.say("why?").trace
    late = datetime.fromisoformat("2026-05-04T23:30:00-03:00")
    JsonlTraces(tmp_path / "traces").write(trace.model_copy(update={"ts": late}))
    assert [path.stem for path in (tmp_path / "traces").iterdir()] == [late.astimezone(UTC).date().isoformat()] == ["2026-05-05"]


def test_a_sink_that_fails_takes_no_answer(talk: Conversation, caplog: pytest.LogCaptureFixture) -> None:
    class Full:
        def write(self, trace: TurnTrace) -> None:
            raise OSError("ZEBRA: no space left")

    with caplog.at_level(logging.ERROR):
        result = talk.say("why?", traces=Full())
    assert result.reply.kind == "answer" and result.trace.error is None and len(talk.store.turns("s1", 1, 9)) == 1
    assert "OSError" in caplog.text and "ZEBRA" not in caplog.text


def test_a_trace_that_cannot_be_made_says_so_and_has_no_text(talk: Conversation, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise ValueError("ZEBRA")

    monkeypatch.setattr(record, "redact", broken)
    result = talk.say("a question", output("An answer [1]."))
    line = json.loads(talk.written[0].model_dump_json())
    assert result.reply.text == "An answer [1]." and line["error"] == {"step": "trace", "type": "ValueError", "aborted": False}
    assert line["response"] is line["query"] is line["llm"] is None and "ZEBRA" not in json.dumps(line)


def test_an_aborted_turn_that_wrote_is_no_trace(talk: Conversation) -> None:
    fields = dict(talk.say("why?").trace)
    with pytest.raises(ValidationError, match="aborted turn"):
        TurnTrace(**{**fields, "error": {"step": "llm", "type": "X", "aborted": True}})
    with pytest.raises(ValidationError):
        TurnTrace(**{**fields, "error": {"step": "llm", "type": "a text: of an error", "aborted": False}})
