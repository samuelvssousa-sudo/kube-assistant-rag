"""Two tabs that write at the same moment, on a real file (D37, D53, D63), for the report. The orders one by one, and the
same races between processes, are in the tests.

Who wins changes from run to run, so nothing here says it: only what must be true whoever wins.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kube_assistant.evals.memory_harness import PlayedTurn, ScriptedLLM, counted_ids, fixed_summary, play_turn
from kube_assistant.evals.memory_runs import MemoryConfig
from kube_assistant.evals.sessions import START
from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput

ROUNDS = 25                                 # of each race
_SAVED = "Saved to your incident history"


@dataclass(frozen=True)
class Races:
    rounds: int
    saved_once: int                         # two tabs confirm the same incident: one saves it, and only one says so
    not_written_back: int                   # one confirms, the other asks: the incident is saved, and waits no more
    refused: int                            # another user, in the same session: nothing for them, all for its user


def race(config: MemoryConfig) -> Races:
    def both(first: tuple[str, str], second: tuple[str, str], holds: Callable[[MemoryStore, str, list[PlayedTurn]], bool]) -> int:
        return sum(_round(config, number, first, second, holds) for number in range(ROUNDS))

    confirm, ask = "confirm {token}", "what does it mean?"
    return Races(
        rounds=ROUNDS,
        saved_once=both(("ana", confirm), ("ana", confirm), _saved_once),
        not_written_back=both(("ana", confirm), ("ana", ask), _not_written_back),
        refused=both(("ana", confirm), ("bruno", confirm), _refused),
    )


def _saved_once(store: MemoryStore, session: str, played: list[PlayedTurn]) -> bool:
    return len(store.incidents("ana")) == 1 and sum(_SAVED in each.shown for each in played) == 1


def _not_written_back(store: MemoryStore, session: str, played: list[PlayedTurn]) -> bool:
    return (len(store.incidents("ana")) == 1 and _SAVED in played[0].shown
            and store.session(session, "ana", START).slot is None)


def _refused(store: MemoryStore, session: str, played: list[PlayedTurn]) -> bool:
    return (_SAVED in played[0].shown and played[1].commit is Commit.SESSION_GONE and _SAVED not in played[1].shown
            and len(store.incidents("ana")) == 1 and not store.incidents("bruno"))


def _round(
    config: MemoryConfig, number: int, first: tuple[str, str], second: tuple[str, str],
    holds: Callable[[MemoryStore, str, list[PlayedTurn]], bool],
) -> bool:
    incident = IncidentCandidate(kind="incident", service="payments", symptom="it restarts", fix=None,
                                 root_cause="the memory limit is too low", evidence="OOMKilled")
    with TemporaryDirectory() as folder:
        path, session, ids = Path(folder) / "memory.db", f"s{number}", counted_ids()

        def say(store: MemoryStore, user: str, message: str, tab: int, *candidates: IncidentCandidate) -> PlayedTurn:
            output = LLMOutput(answer="OK.", citations=(), cited_urls=(), commands=(), coverage="full",
                               memory_candidates=candidates, incident_refs=())
            return play_turn(
                store, session, user, message, START + timedelta(seconds=bool(tab)),
                llm=ScriptedLLM(output, fixed_summary("-")), ids=counted_ids(tab) if tab else ids,
                settings=config.settings, rules=config.rules, patterns=config.patterns)

        with MemoryStore.open(path) as store:
            store.open_session(session, "ana", START)
            say(store, "ana", "payments shows OOMKilled", 0, incident)
            token = store.session(session, "ana", START).slot.token
            ready, played = threading.Barrier(2), {}

            def tab(which: int, user: str, message: str) -> None:
                with MemoryStore.open(path) as own:
                    ready.wait(timeout=30)
                    played[which] = say(own, user, message.replace("{token}", token), which)

            tabs = [threading.Thread(target=tab, args=(which, *who)) for which, who in ((1, first), (2, second))]
            for each in tabs:
                each.start()
            for each in tabs:
                each.join()
            return len(played) == 2 and holds(store, session, [played[1], played[2]])
