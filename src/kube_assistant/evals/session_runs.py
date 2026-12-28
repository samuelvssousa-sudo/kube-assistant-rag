"""The scenarios of one session (``evals/datasets/sessions.yaml``), and any other conversation that a test makes.

``Player.say`` is one turn of ``memory_harness.play_turn``, with a short way to say what the LLM proposes, and with
always the same tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import count

from kube_assistant.evals.memory_harness import Ids, ScriptedLLM, play_turn
from kube_assistant.evals.session_cases import Diagnosis, SessionCase, SessionStep
from kube_assistant.evals.sessions import START
from kube_assistant.memory import Commit, MemorySettings, MemoryStore, Summarize
from kube_assistant.rules import RuleSet, SecretPatterns
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate, ProposedCommand
from kube_assistant.schemas.memory import Summary, Turn, TurnContext
from kube_assistant.schemas.memory_trace import MemoryWrites

HELD_TOKEN, INCIDENT_TOKEN = "7f3a", "1c1d"
_HELD = ProposedCommand(command="kubectl delete pod web-7d4", purpose="")


def listed(previous: Summary | None, turns: Sequence[Turn]) -> str:
    """A summary that says exactly what it was made from: "T1 T2 T3"."""
    return " ".join([*([previous.text] if previous else []), *(f"T{turn.number}" for turn in turns)])


def unavailable(previous: Summary | None, turns: Sequence[Turn]) -> str:
    raise ConnectionError("the provider is down")


@dataclass(frozen=True)
class Said:
    """One turn. ``commit`` None: there was no such session."""

    commit: Commit | None = None
    reply: str | None = None                # made by the code; None: the LLM answered
    context: TurnContext | None = None      # of a turn that reached the LLM
    writes: MemoryWrites | None = None


class Player:
    def __init__(self, store: MemoryStore, settings: MemorySettings, rules: RuleSet, patterns: SecretPatterns) -> None:
        self.store, self.settings, self.rules, self.patterns = store, settings, rules, patterns
        self._messages, self._actions = count(1), count(1)

    def say(
        self, session: str, user: str, text: str, now: datetime, *, remembers: dict[str, str] | None = None,
        diagnoses: Diagnosis | None = None, holds: bool = False, summarize: Summarize = listed,
    ) -> Said:
        candidates = [ProfileCandidate(kind="profile", key=key, value=value) for key, value in (remembers or {}).items()]
        if diagnoses is not None:
            candidates.append(IncidentCandidate(
                kind="incident", service=diagnoses.service, symptom="it restarts",
                root_cause="the memory limit is too low", fix=None, evidence=diagnoses.evidence))
        output = LLMOutput(answer="OK.", citations=(), cited_urls=(), commands=(_HELD,) if holds else (), coverage="full",
                           memory_candidates=candidates, incident_refs=())
        ids = Ids(message=lambda: f"m{next(self._messages)}", action=lambda: f"act-{next(self._actions)}",
                  token=lambda: HELD_TOKEN if holds else INCIDENT_TOKEN, incident=lambda: f"inc_{INCIDENT_TOKEN * 2}")
        played = play_turn(self.store, session, user, text, now, llm=ScriptedLLM(output, summarize), ids=ids,
                           settings=self.settings, rules=self.rules, patterns=self.patterns)
        if played.preprocess is None:
            return Said()
        return Said(played.commit, played.shown if played.context is None else None, played.context, played.writes)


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
