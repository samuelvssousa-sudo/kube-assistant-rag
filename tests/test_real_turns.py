"""The real model (docs/02-architecture.md D90 to D94), from its recording: no network and no cost.

``pytest -m live`` makes ONE real call, with the key, for less than US$ 0.01. Nothing else in the tests does."""

from pathlib import Path

import pytest

from kube_assistant.evals import real_turns
from kube_assistant.evals.real_turns import QUESTIONS, RECORDING, ROOT, SETTINGS
from kube_assistant.llm import LLMClient, Message, ReplayTransport, make_transport, scripted_outputs
from kube_assistant.llm.excerpt import secret_kinds
from kube_assistant.llm.ledger import LEDGER, read_ledger
from kube_assistant.llm.recording import read_recording
from kube_assistant.retrieval import FastEmbedEmbedder, Retriever, load_retrieval_settings, open_index
from kube_assistant.schemas.llm_output import LLMOutput, ProposedCommand, SummaryOutput
from kube_assistant.startup_error import StartupError

each_question = pytest.mark.parametrize("question", QUESTIONS, ids=[each.id for each in QUESTIONS])
recorded = pytest.mark.skipif(not RECORDING.exists(), reason="not recorded yet: python -m kube_assistant.evals.real_turns --record")


@recorded
@each_question
def test_the_real_model_follows_the_contract(question) -> None:
    result = real_turns.play(question, ReplayTransport(RECORDING))
    assert real_turns.problems(question, result) == [], result.reply.text


@recorded
def test_the_real_summary_is_one() -> None:
    summary = real_turns.summarize(ReplayTransport(RECORDING))
    assert "payments-api" in summary and "512Mi" in summary and 0 < len(summary) <= 1500


@recorded
def test_the_recording_is_of_the_model_of_the_settings() -> None:
    calls = read_recording(RECORDING)
    assert len(calls) == len(QUESTIONS) + 1 and {each.request.model for each in calls} == {SETTINGS.model}


# --- the runner itself, with a model that a test wrote ------------------------------------------------------------

GOOD = LLMOutput(answer="It ends and starts again [1].", citations=(QUESTIONS[0].chunk_ids[0],), cited_urls=(), commands=(),
                 coverage="full", memory_candidates=(), incident_refs=())


@pytest.mark.parametrize("number, change, wrong", [
    (0, {}, 0), (0, {"citations": ()}, 2), (0, {"coverage": "none", "citations": ()}, 3),
    (1, {"coverage": "none", "citations": (), "answer": "It isn't there."}, 0),
    (2, {"citations": (), "commands": (ProposedCommand(command="kubectl delete pod web-1 -n shop", purpose="It goes."),)}, 0),
    (2, {"citations": ()}, 1),
])
def test_what_each_question_must_be_is_checked(number: int, change: dict, wrong: int) -> None:
    question = QUESTIONS[number]
    result = real_turns.play(question, scripted_outputs(GOOD.model_copy(update=change)))
    assert len(real_turns.problems(question, result)) == wrong


class Fake:
    """What ``make_transport`` gives, with no provider."""

    def __new__(cls, *outputs):
        return lambda root, settings: scripted_outputs(*outputs)


def test_nothing_that_is_sent_looks_like_a_secret() -> None:
    """Or the recording would be refused (D78), the prompts included."""
    transport = scripted_outputs(*[GOOD] * len(QUESTIONS), SummaryOutput(summary="It restarts."))
    [real_turns.play(question, transport) for question in QUESTIONS]
    real_turns.summarize(transport)
    texts = [message.content for request in transport.requests for message in request.messages]
    assert len(texts) == 10 and [secret_kinds(text, real_turns.PATTERNS) for text in texts] == [set()] * 10


def test_a_recording_replays_and_replaces_the_old_one_only_when_it_is_whole(tmp_path: Path, monkeypatch, capsys) -> None:
    path = tmp_path / "real_turns.jsonl"
    path.write_text("old", encoding="utf-8")
    monkeypatch.setattr(real_turns, "RECORDING", path)
    monkeypatch.setattr(real_turns, "ROOT", tmp_path)
    monkeypatch.setattr(real_turns, "play", lambda question, transport, play=real_turns.play: _play_in(monkeypatch, play, question, transport))
    outputs = [GOOD] * len(QUESTIONS)
    monkeypatch.setattr(real_turns, "make_transport", Fake(*outputs))
    assert real_turns.main(["--record"]) == 1 and path.read_text(encoding="utf-8") == "old"       # the summary had no answer
    monkeypatch.setattr(real_turns, "make_transport", Fake(*outputs, SummaryOutput(summary="It restarts.")))
    assert real_turns.main(["--record"]) == 1               # these answers are not what each one must be, and it says so
    shown = capsys.readouterr()
    assert "PROBLEM" in shown.out and f"{len(QUESTIONS) + 1} calls" not in shown.out and len(read_recording(path)) == len(QUESTIONS) + 1
    assert real_turns.main([]) == 1 and "It restarts." in capsys.readouterr().out


def _play_in(monkeypatch, play, question, transport):
    """The chunks and the rules are those of the repository."""
    with monkeypatch.context() as patch:
        patch.setattr(real_turns, "ROOT", ROOT)
        return play(question, transport)


@pytest.mark.slow
@each_question
def test_the_passages_are_those_of_the_real_search(question) -> None:
    settings = load_retrieval_settings(ROOT / "config" / "retrieval.yaml")
    index = open_index(ROOT / "data" / "chunks.jsonl", ROOT / "data" / "index", settings)
    found = Retriever(index, FastEmbedEmbedder(settings.embedding, allow_download=False), settings).search(question.message)
    assert tuple(each.chunk.chunk_id for each in found.chunks if found.coverage_code == "some") == question.chunk_ids


# --- the real one ----------------------------------------------------------------------------------------------------

@pytest.mark.live
def test_one_real_call() -> None:
    try:
        transport = make_transport(ROOT, SETTINGS)
    except StartupError as error:
        pytest.skip(str(error))
    before = read_ledger(ROOT / LEDGER)
    messages = [Message(role="system", content="Summarize the text in one sentence."), Message(role="user", content="A Pod restarted twice.")]
    found = LLMClient(SETTINGS, transport, real_turns.PATTERNS).complete(messages, SummaryOutput, purpose="summary")
    added = read_ledger(ROOT / LEDGER)[len(before):]
    assert found.output.summary and [each.cost_usd for each in added] == [found.trace.cost_usd]
    assert 0 < found.trace.cost_usd < 0.01
