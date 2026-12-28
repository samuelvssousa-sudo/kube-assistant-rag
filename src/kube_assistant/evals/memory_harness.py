"""One whole turn through the memory, with a scripted LLM (docs/02-architecture.md §3, D64).

**This is not the orchestrator.** There is no retrieval, no prompt, no real LLM, no timeout and no degraded answer
(§3.7): it runs the steps that touch the memory, in the order of §3 and with no shortcut. The scenarios it plays are
data (``evals/datasets/cross_session.yaml``, ``memory_traps.yaml``, ``sessions.yaml``). When the orchestrator exists it
has to pass the same ones, and this module can be deleted.

It imports only the public API of `memory/` and of `rules/`, and a test checks it: what it lacks, the orchestrator would
lack too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count

from kube_assistant.memory import (
    Commit,
    MemorySettings,
    MemoryStore,
    Summarize,
    check,
    check_incident,
    conflict_reply,
    incident_updates,
    load_turn,
    memory_writes,
    profile_updates,
    summary_update,
)
from kube_assistant.rules import PreprocessTrace, RuleSet, SecretPatterns, guard, preprocess
from kube_assistant.schemas.guard import GuardContext, GuardedAnswer, GuardEvent
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate
from kube_assistant.schemas.memory import CommandWrite, Summary, Turn, TurnContext, TurnWrite
from kube_assistant.schemas.memory_trace import MemoryWrites
from kube_assistant.schemas.profile import UserMessage


@dataclass
class ScriptedLLM:
    """What the model returns in this turn, whatever it is asked. ``contexts``: what it was given."""

    output: LLMOutput
    summarize: Summarize
    contexts: list[TurnContext] = field(default_factory=list)

    def answer(self, context: TurnContext) -> LLMOutput:
        self.contexts.append(context)
        return self.output


@dataclass(frozen=True)
class Ids:
    """Where the random values of a turn come from."""

    message: Callable[[], str]
    action: Callable[[], str]
    token: Callable[[], str]
    incident: Callable[[], str]


def counted_ids(tab: int = 0) -> Ids:
    """Never the same one twice, and the same ones in every run. ``tab``: up to 15 tabs share no value."""
    messages, actions, tokens, incidents = count(1), count(1), count((tab << 12) + 0xA00), count((0xA0 + tab) << 24)
    return Ids(message=lambda: f"m{tab}-{next(messages)}", action=lambda: f"act{tab}-{next(actions)}",
               token=lambda: f"{next(tokens):04x}", incident=lambda: f"inc_{next(incidents):08x}")


@dataclass(frozen=True)
class PlayedTurn:
    commit: Commit
    shown: str                              # all that the user reads: the answer and its notices, or a fixed text
    preprocess: PreprocessTrace | None = None       # None: there was no such session
    context: TurnContext | None = None      # None: the message didn't reach the model
    guard: tuple[GuardEvent, ...] = ()
    writes: MemoryWrites | None = None


def play_turn(
    store: MemoryStore, session_id: str, user_id: str, message: str, now: datetime, *, llm: ScriptedLLM, ids: Ids,
    settings: MemorySettings, rules: RuleSet, patterns: SecretPatterns,
) -> PlayedTurn:
    # Step 1: what the message does to the action that waits, the session commands, the secrets, what was pasted.
    state = store.session(session_id, user_id, now)
    if state is None:
        return PlayedTurn(Commit.SESSION_GONE, conflict_reply(Commit.SESSION_GONE))
    read = preprocess(message, state.slot, now, patterns)
    turn = {"session_id": session_id, "user_id": user_id, "read_version": state.slot_version, "message": read, "now": now,
            "user_message_id": ids.message(), "assistant_message_id": ids.message()}
    if read.to_run is not None:                                     # a session command is the whole turn (D58)
        write = CommandWrite(**turn)
        run = store.run_command(write)
        return PlayedTurn(run.commit, run.reply or conflict_reply(run.commit, read), read.trace,
                          writes=memory_writes(write, run.commit))
    if read.reply is not None:                                      # a confirmation, or an unknown command
        write = TurnWrite(**turn, answer=None, slot=read.confirmation.slot, deferred=state.deferred)
        doors = {"released": store.release, "cancelled": store.cancel}
        commit = doors.get(read.confirmation.outcome, store.commit_turn)(write)
        return PlayedTurn(commit, _reply(commit, write), read.trace, writes=memory_writes(write, commit))

    # Step 2: the memory of the turn.
    context = load_turn(store, session_id, user_id, read, now, settings, read_version=state.slot_version)
    if context is None:
        return PlayedTurn(Commit.SESSION_GONE, conflict_reply(Commit.SESSION_GONE), read.trace)

    # Steps 3 to 6 are not here: no query, no chunk, no version fact, no prompt. Step 7: the model.
    output = llm.answer(context)

    # Step 8: the guard, with the incidents and the cluster version that step 2 loaded.
    cluster = next((fact.value for fact in context.profile if fact.key == "cluster_version"), None)
    guarded = guard(
        output, GuardContext(grounding="enforced", chunks=(), coverage_code="some", version_facts=(), cluster_version=cluster,
                             incident_ids=[each.incident_id for each in context.incidents]),
        rules=rules, new_token=ids.token, new_action_id=ids.action, now=lambda: now,
    )

    # Step 9: what the model proposes to remember, the summary, and all of the turn in one transaction.
    current = UserMessage.of(turn["user_message_id"], read)
    facts = [check(each, (*store.profile_sources(session_id), current), settings.profile)
             for each in output.memory_candidates if isinstance(each, ProfileCandidate)]
    diagnoses = [check_incident(each, (*store.user_messages(session_id), current), rules, now)
                 for each in output.memory_candidates if isinstance(each, IncidentCandidate)]
    profile = profile_updates(facts, context.profile, current.message_id)
    incident = incident_updates(
        diagnoses, waiting=read.confirmation.slot, held=guarded.answer.pending_action, deferred=context.session.deferred,
        saved=store.incidents(user_id), session_id=session_id, new_token=ids.token, new_action_id=ids.action,
        new_incident_id=ids.incident, now=now,
    )
    summary = summary_update(context.summary, context.falling_out, llm.summarize, settings.session, patterns)
    write = TurnWrite(**turn, answer=incident.shown_in(profile.shown_in(guarded.answer)), slot=incident.slot,
                      deferred=incident.deferred, summary=summary.summary, profile=profile.writes)
    commit = store.commit_turn(write)

    # Step 10: what the user reads, only after the write, and the trace.
    return PlayedTurn(commit, _reply(commit, write), read.trace, context, guarded.events,
                      memory_writes(write, commit, facts=facts, incidents=diagnoses, summary=summary))


def _reply(commit: Commit, write: TurnWrite) -> str:
    if commit is not Commit.COMMITTED:
        return conflict_reply(commit, write.message)
    commands = write.answer.commands if isinstance(write.answer, GuardedAnswer) else ()
    return "\n\n".join([write.answer_text, *(f"{each.command}\n{each.purpose}" for each in commands)])


def fixed_summary(text: str) -> Summarize:
    def summarize(previous: Summary | None, turns: Sequence[Turn]) -> str:
        return text
    return summarize
