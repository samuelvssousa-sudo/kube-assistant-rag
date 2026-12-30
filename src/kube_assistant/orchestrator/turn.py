"""One turn: the ten steps of docs/02-architecture.md §3, in their order, and what is done when one fails (§3.7).

This module calls the others and decides nothing. The one place where the order isn't that of the table is the beginning:
step 1 reads the message with the action that waits, so the session is read before it, and the rest of the memory after
(D84).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from kube_assistant.context import Assembled, assemble
from kube_assistant.memory import (
    Commit,
    check,
    check_incident,
    conflict_reply,
    incident_updates,
    load_turn,
    memory_writes,
    profile_updates,
    summary_update,
    without_memory,
)
from kube_assistant.orchestrator.failures import MEMORY_NOT_USED, NOT_DONE_REPLY, NOT_SAVED, aborted_text
from kube_assistant.orchestrator.query import search_query
from kube_assistant.orchestrator.record import TurnRecord
from kube_assistant.orchestrator.reply import answer_reply, fixed_reply, unsaved_reply
from kube_assistant.orchestrator.services import Services
from kube_assistant.rules import GuardResult, Preprocessed, guard, preprocess, version_facts
from kube_assistant.schemas.guard import GuardContext
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate
from kube_assistant.schemas.memory import CommandWrite, SessionState, TurnContext, TurnWrite
from kube_assistant.schemas.memory_trace import MemoryWrites
from kube_assistant.schemas.profile import UserMessage
from kube_assistant.schemas.reply import Reply
from kube_assistant.schemas.turn_trace import PendingTrace, RetrievedTrace, TurnTrace


@dataclass(frozen=True)
class TurnResult:
    reply: Reply
    trace: TurnTrace


def run_turn(services: Services, session_id: str, user_id: str, message: str) -> TurnResult:
    """Answer one message. It never raises: what fails becomes a fixed text, or an answer that says what it lacks. The
    trace is written whatever the end. ``message`` is not blank, and ``session_id`` is of a session that was opened."""
    now = services.now()                    # one moment for the whole turn
    record = TurnRecord(services, session_id, user_id, now)
    turn = _Turn(services, record, {"session_id": session_id, "user_id": user_id, "now": now})
    try:
        reply = turn.answer(message)
    except Exception as error:              # in the table or not: nothing raw reaches the interface
        record.aborted(error)
        reply = fixed_reply(aborted_text(record.current, error))
    return TurnResult(reply, record.write(reply))


@dataclass(frozen=True)
class _Turn:
    services: Services
    record: TurnRecord
    who: dict[str, Any]                     # the session, the user and the moment, as the store asks for them

    def answer(self, message: str) -> Reply:
        services, record = self.services, self.record

        # The session, for the slot that step 1 reads the message with. None: it couldn't be read.
        state = None
        with record.step("load"):
            try:
                state = services.store.session(**self.who)
                if state is None:
                    return self._no_session()
            except sqlite3.Error as error:
                record.degraded(error)

        # Step 1: from here on, only what it redacted exists.
        with record.step("preprocess"):
            read = preprocess(message, state and state.slot, self.who["now"], services.patterns)
        record.note(preprocess=read.trace)
        if read.reply is not None or read.to_run is not None:
            return self._answered_by_code(state, read)

        # Step 2.
        context = state and self._load(state, read)
        if context is None:                 # the memory failed: the turn goes on without it, and isn't written
            return self._answer(read, without_memory(**self.who), None)
        if isinstance(context, Reply):
            return context
        return self._answer(read, context, state)

    # --- without the model -----------------------------------------------------------------------------

    def _no_session(self) -> Reply:
        self.record.note(memory_writes=MemoryWrites(commit=Commit.SESSION_GONE.value))
        return fixed_reply(conflict_reply(Commit.SESSION_GONE))

    def _answered_by_code(self, state: SessionState | None, read: Preprocessed) -> Reply:
        """A session command, or a confirmation. What it did is said only after the store did it."""
        store, record = self.services.store, self.record
        if state is None:
            return fixed_reply(NOT_DONE_REPLY)
        with record.step("memory"):
            try:
                if read.to_run is not None:
                    write = CommandWrite(**self._writes(state, read))
                    run = store.run_command(write)
                    commit, text = run.commit, run.reply
                else:
                    write = TurnWrite(**self._writes(state, read), answer=None, slot=read.confirmation.slot,
                                      deferred=state.deferred)
                    doors = {"released": store.release, "cancelled": store.cancel}
                    commit, text = doors.get(read.confirmation.outcome, store.commit_turn)(write), read.reply
            except sqlite3.Error as error:
                record.degraded(error)
                return fixed_reply(NOT_DONE_REPLY)
            record.note(memory_writes=memory_writes(write, commit))
        return fixed_reply(text if commit is Commit.COMMITTED else conflict_reply(commit, read))

    # --- steps 2 to 8 -----------------------------------------------------------------------------------

    def _load(self, state: SessionState, read: Preprocessed) -> TurnContext | Reply | None:
        """A reply: the session ended since step 1. None: the memory can't be read."""
        with self.record.step("load"):
            try:
                context = load_turn(self.services.store, message=read, settings=self.services.settings.memory,
                                    read_version=state.slot_version, **self.who)
            except sqlite3.Error as error:
                self.record.degraded(error)
                return None
        if context is None:
            return self._no_session()
        self.record.note(memory_loaded=context.trace)
        return context

    def _answer(self, read: Preprocessed, context: TurnContext, state: SessionState | None) -> Reply:
        """``state`` None: the turn has no memory, so nothing of it is written."""
        assembled, coverage = self._found(read, context)
        with self.record.step("llm"):
            completion = self.services.llm.complete(assembled.messages, LLMOutput, purpose="answer")
        self.record.answered(completion)
        guarded = self._guarded(completion.output, context, assembled, coverage)
        if state is None:
            with self.record.step("reply"):
                return unsaved_reply(guarded.answer, assembled.chunks, MEMORY_NOT_USED)
        return self._remembered(read, context, state, completion.output, guarded, assembled)

    def _found(self, read: Preprocessed, context: TurnContext) -> tuple[Assembled, str]:
        services, record, settings = self.services, self.record, self.services.settings
        with record.step("query"):
            query = search_query(read.text, context.window, context.incidents, settings.query)
        record.note(query=query)
        with record.step("retrieval"):
            found = services.retriever.search(query)
            record.note(coverage_code=found.coverage_code, retrieval=[
                RetrievedTrace(chunk_id=each.chunk.chunk_id, bm25=each.bm25_score, dense=each.dense_score, rank=each.rank)
                for each in found.chunks])
        with record.step("version_facts"):
            facts = version_facts([each.chunk for each in found.chunks], context.cluster_version, settings.docs_version)
        with record.step("context"):
            assembled = assemble(context, found, facts, read, services.prompt, settings.context)
        record.note(context=assembled.trace, version_facts=assembled.version_facts)
        return assembled, found.coverage_code

    def _guarded(self, output: LLMOutput, context: TurnContext, assembled: Assembled, coverage: str) -> GuardResult:
        """With what the model read, and not all that was found: it can't cite a passage that was left out (D82)."""
        ids = self.services.ids
        with self.record.step("guard"):
            result = guard(
                output, GuardContext(
                    grounding="enforced", chunks=assembled.chunks, coverage_code=coverage,
                    version_facts=assembled.version_facts, cluster_version=context.cluster_version,
                    incident_ids=[each.incident_id for each in context.incidents]),
                rules=self.services.rules, new_token=ids.token, new_action_id=ids.action_id, now=lambda: self.who["now"])
        self.record.note(guard=result.events)
        return result

    # --- steps 9 and 10 ---------------------------------------------------------------------------------

    def _remembered(self, read: Preprocessed, context: TurnContext, state: SessionState, output: LLMOutput,
                    guarded: GuardResult, assembled: Assembled) -> Reply:
        services, record = self.services, self.record
        store, ids, settings, now = services.store, services.ids, services.settings.memory, self.who["now"]
        fields, before = self._writes(state, read), read.confirmation.slot
        current = UserMessage.of(fields["user_message_id"], read)
        try:
            with record.step("memory"):
                facts = [check(each, (*store.profile_sources(state.session_id), current), settings.profile)
                         for each in output.memory_candidates if isinstance(each, ProfileCandidate)]
                diagnoses = [check_incident(each, (*store.user_messages(state.session_id), current), services.rules, now)
                             for each in output.memory_candidates if isinstance(each, IncidentCandidate)]
                profile = profile_updates(facts, context.profile, current.message_id)
                incident = incident_updates(
                    diagnoses, waiting=before, held=guarded.answer.pending_action, deferred=context.session.deferred,
                    saved=store.incidents(state.user_id), session_id=state.session_id, new_token=ids.token,
                    new_action_id=ids.action_id, new_incident_id=ids.incident_id, now=now)
            with record.step("summary"):
                summary = summary_update(context.summary, context.falling_out, services.summarize, settings.session,
                                         services.patterns)
            # What the user reads is ready before the write, and shown only after it.
            with record.step("reply"):
                answer = incident.shown_in(profile.shown_in(guarded.answer))
                offered = None if incident.slot == before else incident.slot
                reply = answer_reply(answer, assembled.chunks, offered)
            with record.step("memory"):
                write = TurnWrite(**fields, answer=answer, slot=incident.slot, deferred=incident.deferred,
                                  summary=summary.summary, profile=profile.writes)
                commit = store.commit_turn(write)
                record.note(memory_writes=memory_writes(write, commit, facts=facts, incidents=diagnoses, summary=summary))
        except sqlite3.Error as error:
            record.degraded(error)
            with record.step("reply"):
                return unsaved_reply(guarded.answer, assembled.chunks, NOT_SAVED)
        if commit is not Commit.COMMITTED:
            return fixed_reply(conflict_reply(commit, read))
        if offered is not None:
            record.note(pending_action=PendingTrace(action_id=offered.action_id, type=offered.type))
        return reply

    def _writes(self, state: SessionState, read: Preprocessed) -> dict[str, Any]:
        ids = self.services.ids
        return {**self.who, "read_version": state.slot_version, "message": read, "user_message_id": ids.message_id(),
                "assistant_message_id": ids.message_id()}
