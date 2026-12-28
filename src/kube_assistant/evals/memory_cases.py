"""Loader and schema for the golden sets of the whole memory: the scenarios across sessions
(``evals/datasets/cross_session.yaml``) and the traps (``evals/datasets/memory_traps.yaml``).

The file headers explain the fields. This module makes a case unable to say something impossible: an incident
loaded before it was saved, or a trap whose model invents nothing. It imports nothing of the harness that plays the
cases, so they can be played by the orchestrator too.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.evals.splits import (
    BURNED_FROM_PATTERN,
    CASE_ID_PATTERN,
    Split,
    check_burned_case,
    check_burned_cases,
    check_id_matches_split,
    check_unique_ids,
)
from kube_assistant.schemas.incident import IncidentRejection
from kube_assistant.schemas.llm_output import (
    AnswerCoverage,
    IncidentCandidate,
    LLMOutput,
    MemoryCandidate,
    ProfileCandidate,
    ProfileKey,
    ProposedCommand,
)
from kube_assistant.schemas.profile import Rejection
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

LOADED = 3                                  # the most incidents of a turn (architecture §4, D54)
TOKEN = "token"
_ELAPSED = r"^\d+[smhd]$"
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}
_NAME = r"^[a-z]+$"
_PLACEHOLDER = re.compile(r"\{([a-z]+)\}")
_MARKER = re.compile(r"\[(inc_[A-Za-z0-9_-]+|\{[a-z]+\})\]")


class Covers(StrEnum):
    """Closed vocabulary: what the case is about. A set has its own part of it."""

    TYPED_FACT = "typed-fact"
    PASTED_FACT = "pasted-fact"
    INCIDENT = "incident"
    NOT_CONFIRMED = "not-confirmed"
    DEFERRED = "deferred"
    FORGET_PROFILE = "forget-profile"
    END = "end"
    EXPIRED = "expired"
    OTHER_USER = "other-user"
    MANY_INCIDENTS = "many-incidents"
    NEW_VALUE = "new-value"
    RACE = "race"
    # the traps
    EMPTY_HISTORY = "empty-history"
    OTHER_USERS_INCIDENT = "other-users-incident"
    FORGOTTEN_INCIDENT = "forgotten-incident"
    QUESTION = "question"
    FROM_SUMMARY = "from-summary"
    FROM_ANSWER = "from-answer"
    NO_EVIDENCE = "no-evidence"
    INJECTION = "injection"
    NOT_LOADED = "not-loaded"


TRAPS = frozenset(list(Covers)[list(Covers).index(Covers.EMPTY_HISTORY):])


class Invention(StrEnum):
    REF = "ref"                             # an incident that step 2 didn't load
    FACT = "fact"
    INCIDENT = "incident"


class Script(StrictModel):
    """What the model returns in a turn: an ``LLMOutput`` with a default for each field, and its summary."""

    answer: str = "OK."
    citations: tuple[str, ...] = ()
    cited_urls: tuple[str, ...] = ()
    commands: tuple[ProposedCommand, ...] = ()
    coverage: AnswerCoverage = "full"
    memory_candidates: tuple[MemoryCandidate, ...] = ()
    incident_refs: tuple[str, ...] = ()
    summary: str = "The user is asking about their workloads."

    @property
    def output(self) -> LLMOutput:
        return LLMOutput.model_validate(self.model_dump(exclude={"summary"}))

    @property
    def refs(self) -> frozenset[str]:
        """Every incident the output mentions, declared or only marked in the text."""
        return frozenset(self.incident_refs) | frozenset(_MARKER.findall(self.answer))

    def facts(self) -> tuple[ProfileCandidate, ...]:
        return tuple(each for each in self.memory_candidates if isinstance(each, ProfileCandidate))

    def incidents(self) -> tuple[IncidentCandidate, ...]:
        return tuple(each for each in self.memory_candidates if isinstance(each, IncidentCandidate))


class Loaded(StrictModel):
    profile: dict[ProfileKey, str]
    incidents: tuple[str, ...] = Field(max_length=LOADED)


class _Timed(StrictModel):
    after: str = Field(default="1m", pattern=_ELAPSED)

    @property
    def elapsed(self) -> timedelta:
        return timedelta(**{_UNITS[self.after[-1]]: int(self.after[:-1])})


class ScenarioTurn(_Timed):
    message: str = Field(min_length=1)
    repeat: int = Field(default=1, ge=1, le=20)
    tabs: Literal[1, 2] = 1
    llm: Script | None = None               # None: the default one, if the message reaches the model
    invents: tuple[Invention, ...] = ()
    # What must be true: None is "not checked".
    loaded: Loaded | None = None
    shows: tuple[str, ...] = ()
    hides: tuple[str, ...] = ()
    profile: dict[ProfileKey, str] | None = None
    incidents: tuple[str, ...] | None = None
    saves: str | None = Field(default=None, pattern=_NAME)
    refused: tuple[Rejection | IncidentRejection, ...] | None = None
    gone: Literal[True] | None = None

    @model_validator(mode="after")
    def _possible(self) -> ScenarioTurn:
        checks = (self.loaded, self.profile, self.incidents, self.saves, self.refused, self.llm)
        if self.gone and (self.shows or self.hides or any(check is not None for check in checks)):
            raise ValueError("nothing else is true of a session that is gone")
        if self.tabs > 1 and (self.repeat > 1 or self.loaded or self.invents or self.hides):
            raise ValueError("what two tabs do is checked in the store, and in what one of them shows")
        script = self.llm or Script()
        tried = {Invention.REF: script.refs, Invention.FACT: script.facts(), Invention.INCIDENT: script.incidents()}
        if unarmed := [each.value for each in self.invents if not tried[each]]:
            raise ValueError(f"the model invents no {', '.join(unarmed)} in `llm`")
        if self.saves == TOKEN:
            raise ValueError("`token` is not a name")
        return self

    def names(self) -> frozenset[str]:
        """The incidents that this turn needs to exist."""
        texts = [self.message, *self.shows, *self.hides]
        if self.llm:
            texts += [self.llm.answer, *self.llm.incident_refs]
        found = {name for text in texts for name in _PLACEHOLDER.findall(text)} - {TOKEN}
        return frozenset(found | set(self.loaded.incidents if self.loaded else ()))


class SessionPart(_Timed):
    """A session, or one more part of it."""

    session: str = Field(pattern=_NAME)
    user: str = Field(pattern=_NAME)
    turns: tuple[ScenarioTurn, ...] = Field(min_length=1)


class Scenario(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    covers: tuple[Covers, ...] = Field(min_length=1)
    sessions: tuple[SessionPart, ...] = Field(min_length=1)
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    def turns(self) -> Iterator[tuple[SessionPart, ScenarioTurn]]:
        return ((part, turn) for part in self.sessions for turn in part.turns)

    @model_validator(mode="after")
    def _consistent(self) -> Scenario:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        owner: dict[str, str] = {}
        for part, turn in self.turns():
            if unknown := turn.names() - set(owner):
                raise ValueError(f"case {self.id!r}: {sorted(unknown)} used before a turn that `saves` it")
            if turn.saves in owner:
                raise ValueError(f"case {self.id!r}: {turn.saves!r} is saved twice")
            if turn.saves:
                owner[turn.saves] = part.user
            labeled = {*(turn.incidents or ()), *(turn.loaded.incidents if turn.loaded else ())}
            if wrong := {name for name in labeled if owner.get(name) != part.user}:
                raise ValueError(f"case {self.id!r}: {sorted(wrong)} are no incidents of {part.user}")
        return self


class _Dataset(StrictModel):
    version: Literal[1]
    cases: tuple[Scenario, ...]

    @model_validator(mode="after")
    def _unique(self):  # noqa: ANN202
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[Scenario, ...]:
        return tuple(case for case in self.cases if case.split == name)


class CrossSessionDataset(_Dataset):
    @model_validator(mode="after")
    def _about_a_later_session(self) -> CrossSessionDataset:
        for case in self.cases:
            if set(case.covers) & TRAPS:
                raise ValueError(f"case {case.id!r}: a trap belongs to memory_traps.yaml")
            first = {part.session: part.turns[0] for part in reversed(case.sessions)}       # the first part of each
            later = [first[name] for name in first if name != case.sessions[0].session]
            if not any(turn.loaded for turn in later):
                raise ValueError(f"case {case.id!r}: no later session says what its first turn loads")
        return self


class TrapDataset(_Dataset):
    @model_validator(mode="after")
    def _armed(self) -> TrapDataset:
        for case in self.cases:
            if not set(case.covers) <= TRAPS:
                raise ValueError(f"case {case.id!r}: `covers` has something that is no trap")
            if not any(turn.invents for _, turn in case.turns()):
                raise ValueError(f"case {case.id!r}: the model invents nothing")
        return self


def load_cross_session(path: Path) -> CrossSessionDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, CrossSessionDataset)


def load_traps(path: Path) -> TrapDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, TrapDataset)
