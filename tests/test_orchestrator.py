"""One turn through the ten steps (docs/02-architecture.md §3, D84, D85, D89). What happens when one of them fails is in
test_orchestrator_failures.py, and whole conversations are in test_memory_scenarios.py and test_session_memory.py."""

import threading
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, RULES, START
from pydantic import ValidationError
from turn_helpers import DELETE, OOM, VERSION, Conversation, output

from kube_assistant.context import golden
from kube_assistant.evals.turns import PASSAGE, FixedSearch, counted_ids
from kube_assistant.llm import LLMClient, scripted_outputs
from kube_assistant.memory import Commit, MemoryStore, load_memory_settings
from kube_assistant.orchestrator import QuerySettings, load_query_settings, run_turn, search_query
from kube_assistant.rules import NOTHING_TO_CONFIRM
from kube_assistant.schemas.llm_output import ProposedCommand
from kube_assistant.schemas.reply import Reply, Source
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
QUERY = load_query_settings(ROOT / "config" / "query.yaml")
LOGS = ProposedCommand(command="kubectl logs web-1", purpose="Its last lines.")
RESTART = ProposedCommand(command="kubectl rollout restart deployment web", purpose="New Pods.")


@pytest.fixture
def talk(tmp_path: Path):
    conversation = Conversation(tmp_path / "memory.db")
    yield conversation
    conversation.store.close()


# --- step 3: the query (D2, D85) -------------------------------------------------------------------------

WEB = golden.incident(service="web", symptom="ImagePullBackOff", incident_id="inc_00000001")
PAYMENTS = golden.incident()
TURNS = golden.turns(3)


@pytest.mark.parametrize("message, window, incidents, expected", [
    ("why is it Pending?", (), (), "why is it Pending?"),
    ("and now?", TURNS, (), "and now?\nQuestion 5: why does it restart?\nQuestion 4: why does it restart?"),
    ("payments-api fails", (), (WEB, PAYMENTS), "payments-api fails\npayments-api CrashLoopBackOff"),
    ("payments-api-7d4f9c6b5d-x2x4z fails", (), (WEB, PAYMENTS),
     "payments-api-7d4f9c6b5d-x2x4z fails\npayments-api CrashLoopBackOff"),                 # one of its Pods, as in D54
    ("payments fails", (), (WEB, PAYMENTS), "payments fails"),                              # another service
    ("It's happening AGAIN!", (), (WEB, PAYMENTS), "It's happening AGAIN!\nweb ImagePullBackOff"),
    ("payments-api is down again", (), (WEB, PAYMENTS), "payments-api is down again\npayments-api CrashLoopBackOff"),
    ("again?", TURNS[:1], (WEB,), "again?\nQuestion 3: why does it restart?"),              # of the conversation
    ("the backend fails", (), (WEB,), "the backend fails"),                                 # `back` is not a word here
    ("again", (), (), "again"),
], ids=["alone", "two-turns", "service", "pod", "other-service", "cue", "service-first", "cue-later", "whole-word", "no-incident"])
def test_the_query(message: str, window, incidents, expected: str) -> None:
    assert search_query(message, window, incidents, QUERY) == expected


def test_the_query_follows_its_file(tmp_path: Path) -> None:
    settings = QuerySettings(version=1, previous_turns=0, recurrence_cues=("anew",))
    assert search_query("anew", (), (WEB,), settings) == "anew\nweb ImagePullBackOff"
    assert search_query("again", TURNS, (WEB,), settings) == "again"
    file = tmp_path / "query.yaml"
    file.write_text("version: 1\nprevious_turns: 2\nrecurrence_cues: [Not one]\n", encoding="utf-8")
    with pytest.raises(InvalidFileError, match="recurrence_cues.0"):
        load_query_settings(file)


# --- a normal turn ---------------------------------------------------------------------------------------

def test_a_turn_from_the_question_to_the_links(talk: Conversation) -> None:
    result = talk.say("Why does web-1 restart?", output(commands=(LOGS, RESTART)))
    assert result.reply == Reply(
        kind="answer", text="Look at the events [1].", coverage="full", sources=(Source(marker=1, url=PASSAGE.url, title="Debug Pods › Events"),),
        commands=({**dict(LOGS), "level": "L0"}, {**dict(RESTART), "level": "L1"}))
    assert "Why does web-1 restart?" in talk.sent and PASSAGE.text in talk.sent
    assert [turn.user for turn in talk.store.turns("s1", 1, 9)] == ["Why does web-1 restart?"]
    assert result.trace.memory_writes.commit == "committed" and result.trace.error is None


def test_the_same_turn_gives_the_same_bytes(tmp_path: Path) -> None:
    def play(name: str) -> list[str]:
        talk = Conversation(tmp_path / name)
        said = [talk.say("we're on 1.31", output(memory_candidates=(VERSION,), commands=(DELETE,))), talk.say("confirm 0a00")]
        talk.store.close()
        return [each.trace.model_dump_json() + each.reply.model_dump_json() for each in said]

    assert play("a.db") == play("b.db")


def test_the_search_gets_the_query_and_the_model_what_was_found(talk: Conversation) -> None:
    search = FixedSearch()
    talk.say("first", retriever=search)
    result = talk.say("password=FAKE-hunter2 and then?", retriever=search)
    assert search.queries[1] == result.trace.query and search.queries[1].endswith("and then?\nfirst")
    assert "FAKE-hunter2" not in search.queries[1] + talk.sent


def test_the_facts_are_of_the_cluster_of_the_profile(talk: Conversation) -> None:
    before = talk.say("we're on 1.31", output(memory_candidates=(VERSION,)), chunks=[golden.RESOURCES])
    after = talk.say("Can I set resources for a Pod?", chunks=[golden.RESOURCES])
    assert [fact.cluster for turn in (before, after) for fact in turn.trace.version_facts] == [None, "1.31"]
    assert [fact.docs_version for fact in after.trace.version_facts] == ["1.38"] and "cluster_version: 1.31" in talk.sent


def test_the_guard_gets_only_what_the_model_read(talk: Conversation) -> None:
    """A passage that the budget left out can't be cited, though it was found (D82)."""
    long = [golden.chunk(f"part-{n}", f"Debug Pods › Part {n}\n\n" + "A sentence. " * 1_200) for n in range(1, 5)]
    result = talk.say("why?", output("See [1] and [2].", citations=(long[0].chunk_id, long[3].chunk_id)), chunks=long)
    assert long[3].chunk_id in result.trace.context.dropped_chunk_ids and len(result.trace.retrieval) == 4
    assert [each.url for each in result.reply.sources] == [long[0].url] and "[2]" not in result.reply.text
    assert [each.reason for each in result.trace.guard] == ["not_retrieved", "orphan_marker"]


def test_nothing_found_reaches_the_model_and_the_guard_replaces_what_it_claims(talk: Conversation) -> None:
    result = talk.say("Who won the match?", output("From memory: they did."), chunks=())
    assert "nothing in the documentation matches" in talk.sent and result.trace.coverage_code == "none"
    assert result.reply.coverage == "none" and result.reply.sources == () and "from memory" in result.reply.text


# --- step 10: the links (D89) and the confirmation -----------------------------------------------------------

@pytest.mark.parametrize("citations", [(), ("made-up:chunk:0",)], ids=["none", "made-up"])
@pytest.mark.parametrize("coverage", ["full", "partial"])
def test_an_answer_that_used_the_documentation_always_links_to_it(talk: Conversation, citations: tuple, coverage: str) -> None:
    chunks = [PASSAGE, golden.RESTARTS, PASSAGE.model_copy(update={"chunk_id": "debug-pods:events:1"})]
    result = talk.say("why?", output("Look at the events.", citations=citations, coverage=coverage), chunks=chunks)
    assert result.reply.sources == (Source(marker=None, url=PASSAGE.url, title=PASSAGE.title), Source(marker=None, url=golden.RESTARTS.url, title=golden.RESTARTS.title))


def test_an_answer_that_did_not_use_it_has_no_link(talk: Conversation) -> None:
    assert talk.say("hello", output("Hello.", citations=(), coverage="none")).reply.sources == ()


@pytest.mark.parametrize("fields, reason", [
    ({"kind": "answer", "coverage": "full"}, "links to it"), ({"kind": "answer"}, "has its coverage"),
    ({"kind": "fixed", "coverage": "none"}, "nothing else"), ({"kind": "fixed", "text": ""}, "nothing else"),
    ({"kind": "answer", "coverage": "none", "confirmation": {"type": "l2_command", "token": "7f3a"}}, "with its notice"),
])
def test_an_impossible_reply_is_refused(fields: dict, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        Reply(**{"text": "x", **fields})


def test_a_held_command_is_asked_for_and_not_shown_until_it_is_confirmed(talk: Conversation) -> None:
    asked = talk.say("How do I remove it?", output("Run `kubectl delete pod web-1`.", commands=(DELETE,)))
    token = asked.reply.confirmation.token
    assert asked.reply.confirmation.type == "l2_command" and asked.trace.pending_action.type == "l2_command"
    assert "kubectl delete" not in asked.reply.model_dump_json() and asked.reply.commands == ()
    between = talk.say("What will it remove?")
    assert between.reply.confirmation is None and between.trace.pending_action is None      # it still waits: not asked again
    done = talk.say(f"confirm {token}")
    assert done.reply.kind == "fixed" and "kubectl delete pod web-1" in done.reply.text
    assert talk.say(f"confirm {token}").reply.text == NOTHING_TO_CONFIRM


def test_an_incident_is_asked_for_saved_and_loaded_in_another_session(talk: Conversation) -> None:
    asked = talk.say("payments-api shows OOMKilled", output(memory_candidates=(OOM,)))
    assert asked.reply.confirmation.type == "save_incident"
    saved = talk.say(f"confirm {asked.reply.confirmation.token}")
    assert saved.trace.memory_writes.incident_saved == asked.trace.memory_writes.incident_offered is not None
    talk.store.open_session("s2", "ana", talk.now)
    later = talk.say("It's happening again", session="s2")
    assert later.trace.query == "It's happening again\npayments-api CrashLoopBackOff"       # UC6
    assert later.trace.memory_loaded.incident_ids == (saved.trace.memory_writes.incident_saved,)


# --- step 1 answers, or there is no session ----------------------------------------------------------------------

def test_the_model_and_the_search_are_asked_only_for_a_normal_message(talk: Conversation) -> None:
    search = FixedSearch()
    for message in ("/memory", "/froget", "confirm 1234", "cancel"):
        result = talk.say(message, [], retriever=search)
        assert result.reply.kind == "fixed" and result.trace.error is None and result.trace.query is None
    assert search.queries == [] and talk.transport.requests == []
    talk.say("why?")
    assert [turn.user for turn in talk.store.turns("s1", 1, 4)] == ["/memory", "/froget", "confirm 1234", "cancel"]


@pytest.mark.parametrize("change", [{"user": "bruno"}, {"session": "none"}, {"after": timedelta(days=2)}],
                         ids=["another-user", "unknown", "expired"])
def test_without_a_session_the_reply_is_one_and_nothing_is_opened(talk: Conversation, change: dict) -> None:
    before = talk.rows()
    result = talk.say("password=FAKE-hunter2 why?", [], **change)
    assert "has ended" in result.reply.text and result.trace.memory_writes.commit == Commit.SESSION_GONE
    assert result.trace.preprocess is None and result.trace.error is None and talk.rows() == before
    assert "FAKE-hunter2" not in result.trace.model_dump_json() and len(talk.written) == 1


def test_a_session_that_ends_between_its_two_reads(talk: Conversation, monkeypatch: pytest.MonkeyPatch) -> None:
    session, seen = talk.store.session, []

    def once(session_id: str, user_id: str, now):
        seen.append(session_id)
        return session(session_id, user_id, now) if len(seen) == 1 else None

    monkeypatch.setattr(talk.store, "session", once)
    result = talk.say("why?", [])
    assert "has ended" in result.reply.text and len(seen) == 2 and result.trace.memory_writes.commit == "session_gone"


def test_another_thread_runs_turns_with_its_own_store(talk: Conversation) -> None:
    talk.say("first")
    model = LLMClient(talk.services.settings.llm, scripted_outputs(output()), PATTERNS)
    found = []

    def tab() -> None:
        with MemoryStore.open(talk.path) as own:
            found.append(run_turn(replace(talk.services, store=own, ids=counted_ids(1), llm=model), "s1", "ana", "second"))

    thread = threading.Thread(target=tab)
    thread.start()
    thread.join()
    assert found[0].trace.error is None and [turn.user for turn in talk.store.turns("s1", 1, 9)] == ["first", "second"]


def test_the_settings_of_a_turn_are_those_of_the_repository(talk: Conversation) -> None:
    talk.say("why?")
    assert talk.services.settings.memory == load_memory_settings(ROOT / "config" / "memory.yaml")
    assert talk.services.rules is RULES and talk.services.patterns is PATTERNS and talk.services.now() > START
