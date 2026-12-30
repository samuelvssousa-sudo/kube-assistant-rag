"""The scenarios of one session (``evals/datasets/sessions.yaml``), and any other conversation that a test makes.

``Player.say`` is one turn of ``turns.play_turn``, through the orchestrator, with a short way to say what the LLM proposes, and with
always the same tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import count

from kube_assistant.evals.session_cases import CommandCase, Diagnosis, SessionCase, SessionStep
from kube_assistant.evals.sessions import START
from kube_assistant.evals.turns import Sent, counted_ids, play_turn
from kube_assistant.memory import Commit, MemorySettings, MemoryStore, Summarize
from kube_assistant.rules import RuleSet, SecretPatterns
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate, ProposedCommand
from kube_assistant.schemas.memory import Summary, Turn
from kube_assistant.schemas.turn_trace import TurnTrace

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
    sent: Sent | None = None                # what the LLM was given of the memory; None: it wasn't asked
    trace: TurnTrace | None = None
    summarized: tuple[int, ...] = ()        # the turns that the summary was asked for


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
        ids = replace(
            counted_ids(), message_id=lambda: f"m{next(self._messages)}", action_id=lambda: f"act-{next(self._actions)}",
            token=lambda: HELD_TOKEN if holds else INCIDENT_TOKEN, incident_id=lambda: f"inc_{INCIDENT_TOKEN * 2}")
        asked: list[int] = []

        def recorded(previous: Summary | None, turns: Sequence[Turn]) -> str:
            asked.extend(turn.number for turn in turns)
            return summarize(previous, turns)

        played = play_turn(self.store, session, user, text, now, output=output, summarize=recorded, ids=ids,
                           memory=self.settings, rules=self.rules, patterns=self.patterns)
        if not played.found:
            return Said()
        return Said(played.commit, None if played.sent else played.shown, played.sent, played.trace, tuple(asked))


def reads_as_labeled(case: CommandCase, player: Player, session: str) -> bool:
    """One message of ``session_commands.yaml`` in a whole turn: the command it is, and whether it reached the model."""
    player.store.open_session(session, "ana", START)
    said = player.say(session, "ana", case.message, START)
    confirms = said.trace.preprocess.confirmation.outcome != "proceed"
    expected = case.expected.kind if case.expected else None
    return said.trace.preprocess.command == expected and (said.sent is None) == (confirms or expected is not None)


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
    sent, got, labeled = said.sent, {"commit": said.commit}, {"commit": Commit.COMMITTED}
    if sent is not None:
        got |= {
            "window": tuple(number for number, _ in (*sent.window[:1], *sent.window[-1:])),
            "summary": said.trace.memory_loaded.summary_through_turn,
            "profile": sent.profile,
            "incidents": tuple(service for _, service in sent.incidents),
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
