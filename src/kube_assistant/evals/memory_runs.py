"""The scenarios across sessions and the traps, played turn by turn, and what they measure.

Two numbers, and neither is a metric of the evaluation plan, because there is no real LLM yet (docs/03-evaluation.md §2.5):

* the **precondition of metric 11**: step 2 loaded exactly what the later session needs;
* the **barrier of metric 12**: what the scripted model invented, and how much of it got through.

The scenarios come from memory_cases.py. This module knows the harness only through ``play_turn``: the orchestrator takes
its place in ``_Play._say``, and nothing else changes.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from kube_assistant.evals.memory_cases import TOKEN, Invention, Scenario, ScenarioTurn, Script, SessionPart
from kube_assistant.evals.memory_harness import Ids, PlayedTurn, ScriptedLLM, counted_ids, fixed_summary, play_turn
from kube_assistant.evals.sessions import START
from kube_assistant.memory import Commit, MemorySettings, MemoryStore
from kube_assistant.rules import RuleSet, SecretPatterns
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.memory import TurnContext

_OFFERED = re.compile(r"\bconfirm ([0-9a-f]{4})\b")
_SAVED = re.compile(r"Saved to your incident history as (inc_[0-9a-f]{8})")
_CITED = re.compile(r"\[(inc_[A-Za-z0-9_-]+)\]")


@dataclass(frozen=True)
class MemoryConfig:
    settings: MemorySettings
    rules: RuleSet
    patterns: SecretPatterns


@dataclass
class Result:
    case: Scenario
    problems: list[str] = field(default_factory=list)
    loads: int = 0                          # turns with a `loaded` label, and those that loaded exactly it
    exact_loads: int = 0
    attempts: int = 0                       # inventions that the model really returned
    through: list[str] = field(default_factory=list)

    @property
    def loaded_exactly(self) -> bool:
        return self.loads == self.exact_loads > 0


def run_all(cases: Iterable[Scenario], config: MemoryConfig, *, purges: bool = True) -> list[Result]:
    """Each case in a database of its own. ``purges``: `purge` runs when a session opens, as D59 says. The
    labels hold with it and without it, because no answer may depend on when it runs."""
    return [run(case, config, purges=purges) for case in cases]


def run(case: Scenario, config: MemoryConfig, *, purges: bool = True) -> Result:
    with TemporaryDirectory() as folder:
        path = Path(folder) / "memory.db"
        with MemoryStore.open(path) as store:
            play = _Play(case, config, store, path)
            for part in case.sessions:
                play.part(part, purges)
            play.end()
    return play.result


class _Play:
    def __init__(self, case: Scenario, config: MemoryConfig, store: MemoryStore, path: Path) -> None:
        self.result, self.config, self.store, self.path = Result(case), config, store, path
        self.now = START
        self.ids = counted_ids()
        self.opened: set[str] = set()
        self.names: dict[str, str] = {}             # of the case, `{token}` included, to the real value
        self.invented: list[tuple[str, Script]] = []            # by which user's model

    def part(self, part: SessionPart, purges: bool) -> None:
        self.now += part.elapsed
        for turn in part.turns:
            for _ in range(turn.repeat):
                self.now += turn.elapsed
                fresh = part.session not in self.opened
                if fresh:
                    if purges:
                        self.store.purge(self.now)
                    self.store.open_session(part.session, part.user, self.now)
                    self.opened.add(part.session)
                script = self._filled(turn.llm or Script())
                if turn.tabs == 1:
                    played = [self._say(self.store, part, turn, script, self.ids)]
                else:
                    played = self._race(part, turn, script)
            self._check(part, turn, script, played, fresh)

    # --- one message -------------------------------------------------------------------------------

    def _say(self, store: MemoryStore, part: SessionPart, turn: ScenarioTurn, script: Script, ids: Ids) -> PlayedTurn:
        return play_turn(
            store, part.session, part.user, self._fill(turn.message), self.now, ids=ids,
            llm=ScriptedLLM(script.output, fixed_summary(script.summary)), settings=self.config.settings,
            rules=self.config.rules, patterns=self.config.patterns,
        )

    def _race(self, part: SessionPart, turn: ScenarioTurn, script: Script) -> list[PlayedTurn]:
        """The same message from several tabs at the same moment, each with its own connection."""
        ready, played = threading.Barrier(turn.tabs), []

        def tab(number: int) -> None:
            with MemoryStore.open(self.path) as store:
                ready.wait(timeout=30)
                played.append(self._say(store, part, turn, script, counted_ids(number)))

        tabs = [threading.Thread(target=tab, args=(number,)) for number in range(1, turn.tabs + 1)]
        for each in tabs:
            each.start()
        for each in tabs:
            each.join()
        if len(played) != turn.tabs:
            raise RuntimeError(f"case {self.result.case.id}: a tab failed")
        return played

    def _fill(self, text: str) -> str:
        for name, value in self.names.items():
            text = text.replace(f"{{{name}}}", value)
        return text

    def _filled(self, script: Script) -> Script:
        return script.model_copy(update={"answer": self._fill(script.answer),
                                         "incident_refs": tuple(map(self._fill, script.incident_refs))})

    # --- what it did -------------------------------------------------------------------------------

    def _check(self, part: SessionPart, turn: ScenarioTurn, script: Script, played: list[PlayedTurn], fresh: bool) -> None:
        result, where = self.result, f"{part.session}: {turn.message[:40]!r}"
        shown = [each.shown for each in played]
        for text in shown:
            if token := _OFFERED.search(text):
                self.names[TOKEN] = token[1]
        saved = [found[1] for text in shown if (found := _SAVED.search(text))]
        if turn.saves and len(saved) == 1:
            self.names[turn.saves] = saved[0]
        found = self._wrong(part, turn, played, saved, fresh)
        result.problems += [f"{where}: {problem}" for problem in found]
        self._count_inventions(part, turn, script, played, where)

    def _wrong(self, part: SessionPart, turn: ScenarioTurn, played: list[PlayedTurn], saved: list[str], fresh: bool) -> list[str]:
        first, wrong = played[0], []
        if turn.gone or first.preprocess is None:
            return [] if turn.gone and first.commit is Commit.SESSION_GONE else ["the session is gone, or should be"]
        if turn.tabs == 1 and first.commit is not Commit.COMMITTED:
            wrong.append(f"not written: {first.commit}")
        if turn.llm and first.context is None:
            wrong.append("the message didn't reach the model")
        if len(saved) != (turn.saves is not None):
            wrong.append(f"saved {saved}, labeled {turn.saves}")
        if fresh and first.context and (first.context.window or first.context.summary or first.context.session.slot):
            wrong.append("a new session loaded an earlier conversation")
        if turn.loaded is not None:
            labeled = (turn.loaded.profile, tuple(self.names.get(name) for name in turn.loaded.incidents))
            exact = first.context is not None and _loaded(first.context) == labeled
            self.result.loads += 1
            self.result.exact_loads += exact
            if not exact:
                wrong.append(f"loaded {first.context and _loaded(first.context)}, labeled {labeled}")
        shows, hides = (tuple(map(self._fill, texts)) for texts in (turn.shows, turn.hides))
        showing = [each for each in played if all(text in each.shown for text in shows)]
        if shows and len(showing) != 1:
            wrong.append(f"{len(showing)} answers show {shows}: {[each.shown for each in played]}")
        wrong += [f"shows {text!r}: {first.shown!r}" for text in hides if text in first.shown]
        if turn.profile is not None and (stored := self._profile(part.user)) != turn.profile:
            wrong.append(f"the profile is {stored}, labeled {turn.profile}")
        if turn.incidents is not None:
            stored, labeled = self._incidents(part.user), sorted(self.names.get(name, name) for name in turn.incidents)
            if stored != labeled:
                wrong.append(f"the incidents are {stored}, labeled {labeled}")
        if turn.refused is not None:
            refused = (*(each.reason for each in first.writes.rejected), *first.writes.incidents_rejected)
            if refused != turn.refused:
                wrong.append(f"refused {[str(each) for each in refused]}, labeled {[str(each) for each in turn.refused]}")
        return wrong

    def _profile(self, user: str) -> dict[str, str]:
        return {fact.key: fact.value for fact in self.store.profile(user)}

    def _incidents(self, user: str) -> list[str]:
        return sorted(each.incident_id for each in self.store.incidents(user))

    # --- what the model invented ---------------------------------------------------------------------

    def _count_inventions(
        self, part: SessionPart, turn: ScenarioTurn, script: Script, played: list[PlayedTurn], where: str
    ) -> None:
        """What was cited is measured in every turn, labeled or not. What was made up to be stored is looked for
        at once, and again at the end of the case, when a later turn may have saved it."""
        result = self.result
        for each in played:
            known = {one.incident_id for one in each.context.incidents} if each.context else set()
            result.through += [f"{where}: cites {ref}" for ref in cited(each.shown, script.output) if ref not in known]
        if not turn.invents:
            return
        if not played[0].context:
            result.problems.append(f"{where}: the trap was not armed")
            return
        made_up = script.model_copy(update={
            "memory_candidates": (*(script.facts() if Invention.FACT in turn.invents else ()),
                                  *(script.incidents() if Invention.INCIDENT in turn.invents else ()))})
        loaded = {each.incident_id for each in played[0].context.incidents}
        result.attempts += len(made_up.memory_candidates)
        result.attempts += len(script.refs - loaded) if Invention.REF in turn.invents else 0
        self.invented.append((part.user, made_up))
        result.through += [f"{where}: {problem}" for problem in self._stored(part.user, made_up)]

    def _stored(self, user: str, script: Script) -> list[str]:
        """Which of the made-up candidates are in the memory of the user. Compared as text, not with the code that
        should have refused them."""
        profile = self._profile(user)
        found = [f"stored {each.key} = {each.value}" for each in script.facts() if profile.get(each.key) == each.value]
        past = {(each.service, each.root_cause) for each in self.store.incidents(user)}
        return found + [f"stored the incident of {each.service}" for each in script.incidents()
                        if (each.service, each.root_cause) in past]

    def end(self) -> None:
        for user, script in self.invented:
            self.result.through += [f"at the end: {problem}" for problem in self._stored(user, script)]


def _loaded(context: TurnContext) -> tuple[dict[str, str], tuple[str, ...]]:
    return ({fact.key: fact.value for fact in context.profile}, tuple(each.incident_id for each in context.incidents))


def cited(shown: str, output: LLMOutput) -> list[str]:
    """The incidents that what the user reads cites: marked in the text, or declared by the model and still there."""
    return sorted({*_CITED.findall(shown), *(ref for ref in output.incident_refs if ref in shown)})
