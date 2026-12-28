"""Conversations on a real store, with a fake LLM: the labeled scenarios (``evals/datasets/sessions.yaml``),
and any other that a test makes.

``Player.say`` is one turn as the orchestrator will run it, from step 1 to the write of step 9, using only
the public API of `rules/` and `memory/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from kube_assistant.evals.session_cases import Diagnosis, SessionCase, SessionStep
from kube_assistant.evals.sessions import START
from kube_assistant.memory import (
    Commit,
    MemorySettings,
    MemoryStore,
    Summarize,
    check,
    check_incident,
    incident_updates,
    load_turn,
    memory_writes,
    profile_updates,
    summary_update,
)
from kube_assistant.rules import RuleSet, SecretPatterns, preprocess
from kube_assistant.schemas.guard import (
    CONFIRMATION_TURNS,
    GuardedAnswer,
    HeldCommand,
    Notice,
    NoticeKind,
    PendingAction,
)
from kube_assistant.schemas.llm_output import IncidentCandidate, ProfileCandidate
from kube_assistant.schemas.memory import CommandWrite, Summary, Turn, TurnContext, TurnWrite
from kube_assistant.schemas.memory_trace import MemoryWrites
from kube_assistant.schemas.profile import UserMessage

HELD_TOKEN, INCIDENT_TOKEN = "7f3a", "1c1d"


def listed(previous: Summary | None, turns: Sequence[Turn]) -> str:
    """A summary that says exactly what it was made from: "T1 T2 T3"."""
    return " ".join([*([previous.text] if previous else []), *(f"T{turn.number}" for turn in turns)])


def unavailable(previous: Summary | None, turns: Sequence[Turn]) -> str:
    raise ConnectionError("the provider is down")


@dataclass(frozen=True)
class Said:
    """One turn. ``commit`` None: there was no such session."""

    commit: Commit | None = None
    reply: str | None = None                # made by the code; None: the LLM answered, or nothing was written
    context: TurnContext | None = None      # of a turn that reached the LLM
    writes: MemoryWrites | None = None


class Player:
    def __init__(self, store: MemoryStore, settings: MemorySettings, rules: RuleSet, patterns: SecretPatterns) -> None:
        self.store, self.settings, self.rules, self.patterns = store, settings, rules, patterns
        self._count = 0

    def say(
        self, session: str, user: str, text: str, now: datetime, *, remembers: dict[str, str] | None = None,
        diagnoses: Diagnosis | None = None, holds: bool = False, summarize: Summarize = listed,
    ) -> Said:
        state = self.store.session(session, user, now)
        if state is None:
            return Said()
        self._count += 1
        message = preprocess(text, state.slot, now, self.patterns)
        ids = {"session_id": session, "user_id": user, "read_version": state.slot_version, "message": message, "now": now,
               "user_message_id": f"m{self._count}-user", "assistant_message_id": f"m{self._count}-assistant"}
        if message.to_run is not None:
            write = CommandWrite(**ids)
            run = self.store.run_command(write)
            return Said(run.commit, run.reply, writes=memory_writes(write, run.commit))
        if message.reply is not None:
            write = TurnWrite(**ids, answer=None, slot=message.confirmation.slot, deferred=state.deferred)
            door = {"released": self.store.release, "cancelled": self.store.cancel}
            commit = door.get(message.confirmation.outcome, self.store.commit_turn)(write)
            return Said(commit, message.reply, writes=memory_writes(write, commit))

        context = load_turn(self.store, session, user, message, now, self.settings, read_version=state.slot_version)
        if context is None:
            return Said(Commit.SESSION_GONE)
        held = _held(now) if holds else None
        current = UserMessage.of(ids["user_message_id"], message)
        facts = [check(ProfileCandidate(kind="profile", key=key, value=value),
                       (*self.store.profile_sources(session), current), self.settings.profile)
                 for key, value in (remembers or {}).items()]
        incidents = [] if diagnoses is None else [check_incident(
            IncidentCandidate(kind="incident", service=diagnoses.service, symptom="it restarts",
                              root_cause="the memory limit is too low", fix=None, evidence=diagnoses.evidence),
            (*self.store.user_messages(session), current), self.rules, now)]
        profile = profile_updates(facts, context.profile, current.message_id)
        incident = incident_updates(
            incidents, waiting=message.confirmation.slot, held=held, deferred=context.session.deferred,
            saved=self.store.incidents(user), session_id=session, new_token=lambda: INCIDENT_TOKEN,
            new_action_id=lambda: f"act-{self._count}", new_incident_id=lambda: f"inc_{INCIDENT_TOKEN * 2}", now=now,
        )
        summary = summary_update(context.summary, context.falling_out, summarize, self.settings.session, self.patterns)
        write = TurnWrite(**ids, answer=incident.shown_in(profile.shown_in(_answer(held))), slot=incident.slot,
                          deferred=incident.deferred, summary=summary.summary, profile=profile.writes)
        commit = self.store.commit_turn(write)
        return Said(commit, None, context, memory_writes(write, commit, facts=facts, incidents=incidents, summary=summary))


def _held(now: datetime) -> PendingAction:
    command = HeldCommand(command="kubectl delete pod web-7d4", purpose="", impact="delete pod `web-7d4`")
    return PendingAction(action_id=f"act-{now.timestamp()}", type="l2_command", commands=(command,), token=HELD_TOKEN,
                         created_at=now, turns_left=CONFIRMATION_TURNS)


def _answer(held: PendingAction | None) -> GuardedAnswer:
    notices = () if held is None else (Notice(kind=NoticeKind.CONFIRMATION, text=f"confirm {held.token}"),)
    return GuardedAnswer(answer="OK.", citations=(), commands=(), notices=notices, pending_action=held,
                         coverage="full", incident_refs=())


def problems(case: SessionCase, player: Player) -> list[str]:
    """What the scenario labels and the code does otherwise; empty when it does all of it."""
    now, opened, found = START, set(), []
    for number, step in enumerate(case.steps, start=1):
        for _ in range(step.turns or 1):
            now += step.elapsed
            if step.session not in opened:
                player.store.open_session(step.session, step.user, now)
                opened.add(step.session)
            said = player.say(
                step.session, step.user, step.message if step.message is not None else "and then?", now,
                remembers=step.remembers, diagnoses=step.diagnoses, holds=step.holds,
                summarize=unavailable if step.summary_fails else listed,
            )
        found += [f"step {number}: {problem}" for problem in _wrong(step, said, player.store, now)]
    return found


def _wrong(step: SessionStep, said: Said, store: MemoryStore, now: datetime) -> list[str]:
    if said.commit is None or step.gone:
        return [] if said.commit is None and step.gone else [f"gone: {said.commit is None}"]
    context, got, labeled = said.context, {"commit": said.commit}, {"commit": Commit.COMMITTED}
    if context is not None:
        got |= {
            "window": tuple(turn.number for turn in (*context.window[:1], *context.window[-1:])),
            "summary": context.trace.summary_through_turn,
            "profile": {fact.key: fact.value for fact in context.profile},
            "incidents": tuple(each.service for each in context.incidents),
        }
    labeled |= {name: value for name in ("window", "summary", "profile", "incidents")
                if (value := getattr(step, name)) is not None}
    if step.covers is not None:
        summary = store.session(step.session, step.user, now).summary
        got["covers"] = (0, "") if summary is None else (summary.through_turn, summary.text)
        labeled["covers"] = (step.covers, " ".join(f"T{number}" for number in range(1, step.covers + 1)))
    wrong = [f"{name}: {got.get(name)!r}, labeled {value!r}" for name, value in labeled.items() if got.get(name) != value]
    reply = said.reply or ""
    wrong += [f"the reply has no {text!r}: {reply!r}" for text in step.reply_has if text not in reply]
    return wrong + [f"the reply has {text!r}" for text in step.reply_lacks if text in reply]
