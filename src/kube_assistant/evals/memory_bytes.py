"""What the memory leaves on the disk: the storage half of the secrets check (docs/03-evaluation.md §5), and whether what
was forgotten is really gone (D65).

A ``SELECT`` sees only the living rows. A page that was freed is still in the file, and the WAL has older copies of the
pages, so both checks search the **bytes** of the database, of its ``-wal`` and of its ``-shm``.

The secrets are those of the golden set of R4, sent through whole turns, each in several places. A leak is any piece of 8
characters or more, as it is or as JSON writes it: the slot and the deferred incident are stored as JSON. The turns go
through the orchestrator (D88), so the whole trace of each one is searched too, and what was sent to the model.
"""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from kube_assistant.evals.memory_runs import MemoryConfig
from kube_assistant.evals.secret_cases import LEAK_WINDOW, SecretCase
from kube_assistant.evals.sessions import START
from kube_assistant.evals.turns import PlayedTurn, counted_ids, fixed_summary, play_turn
from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.orchestrator import Ids
from kube_assistant.rules import redact
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate, ProposedCommand

_TOKEN = re.compile(r"\bconfirm ([0-9a-f]{4})\b")
_USER = "ana"
_MINUTE = timedelta(minutes=1)


# --- the search ------------------------------------------------------------------------------------

def written_forms(text: str) -> frozenset[str]:
    """``text`` as it is, and as JSON may write it."""
    plain, ascii_only = (json.dumps(text, ensure_ascii=ascii_)[1:-1] for ascii_ in (False, True))
    return frozenset({text, *(form for each in (plain, ascii_only) for form in (each, each.replace("/", "\\/")))})


def pieces(text: str) -> frozenset[bytes]:
    """Every piece of 8 characters of each form: a longer one contains one of these."""
    return frozenset(
        form[start:start + LEAK_WINDOW].encode()
        for form in written_forms(text) for start in range(max(1, len(form) - LEAK_WINDOW + 1))
    )


def found_in(texts: Iterable[str], contents: Iterable[bytes], harmless: bytes = b"") -> set[str]:
    """Which of ``texts`` have some piece in some of ``contents``. A piece that is also in ``harmless`` proves nothing."""
    contents = [content for content in contents if content]
    looked_for = {text: [piece for piece in pieces(text) if piece not in harmless] for text in texts}
    if blind := [text for text, left in looked_for.items() if not left]:
        raise ValueError(f"nothing left to look for in {blind}")
    return {text for text, left in looked_for.items() if any(piece in content for piece in left for content in contents)}


def files_of(path: Path) -> dict[str, bytes]:
    """The database as it is on the disk now, by the end of its name. Only this reads it, not SQLite."""
    names = ("", "-wal", "-shm")
    return {name: Path(f"{path}{name}").read_bytes() for name in names if Path(f"{path}{name}").exists()}


def checkpoint(path: Path) -> None:
    """Everything of the WAL into the database, through a connection of its own."""
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()


# --- the secrets -----------------------------------------------------------------------------------

@dataclass
class Leaks:
    seeded: int = 0
    turns: int = 0                          # written, each with a secret in it
    by_place: dict[str, set[str]] = field(default_factory=dict)         # where it was found: the secrets

    @property
    def secrets(self) -> set[str]:
        return set().union(*self.by_place.values())


def search_secrets(cases: Iterable[SecretCase], config: MemoryConfig) -> Leaks:
    """Each case in a session of its own, all in one database, so that its pages are split, freed and used again."""
    cases = [case for case in cases if case.secrets]
    secrets = [secret for case in cases for secret in case.secrets]
    leaks = Leaks(seeded=len(secrets))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "memory.db"
        with MemoryStore.open(path) as store:
            traces: list[bytes] = []
            for case in cases:
                for played in _conversation(case, store, config):
                    leaks.turns += 1
                    traces += _traces(played)
            before = files_of(path)
            checkpoint(path)
            after = files_of(path)
    searched = {"the database": [before[""]], "the -wal": [before["-wal"]], "the -shm": [before["-shm"]],
              "after a checkpoint": after.values(), "the traces and what the model was sent": traces}
    # The labels say what may stay: `"private_key_id": "0000fake"` of one case is in the token of another.
    harmless = "\n".join(case.expected.text for case in cases).encode()
    leaks.by_place = {place: found for place, contents in searched.items()
                      if (found := found_in(secrets, contents, harmless))}
    return leaks


def places(case: SecretCase) -> dict[str, str]:
    """The secret where a user could put it, always with what makes it one: a secret alone is K8 and K12."""
    fence = "`" * (4 if "```" in case.text else 3)
    return {
        "question": f"payments fails, why?\n\n{case.text}",
        "paste": f"{fence}\n{case.text}\n{fence}\nis this right?",
        "forget": f"/forget {case.text}",
        "confirm": f"confirm {case.text}",
    }


def _conversation(case: SecretCase, store: MemoryStore, config: MemoryConfig) -> Iterator[PlayedTurn]:
    session, said, clean = f"s-{case.id}", places(case), redact(case.text, config.patterns).text
    seen = next((line for line in clean.splitlines() if "[REDACTED" in line), clean)
    now, ids = START, _ids(case.id, int(case.id[-3:]) << 8)
    store.open_session(session, _USER, now)

    def say(message: str, evidence: str = "", *, holds: bool = False) -> PlayedTurn:
        nonlocal now
        now += _MINUTE
        incident = IncidentCandidate(kind="incident", service="payments", symptom="it fails", fix=None,
                                     root_cause=f"case {case.id}, {evidence == case.text}, {holds}", evidence=evidence)
        output = _output(*([incident] if evidence else []), holds=holds)
        # The summary's call repeats the message as it was sent: more than a real one can, which never sees it.
        played = play_turn(store, session, _USER, message, now, output=output, summarize=fixed_summary(message),
                           ids=ids, memory=config.settings, rules=config.rules, patterns=config.patterns)
        if played.commit is not Commit.COMMITTED:
            raise RuntimeError(f"{case.id}: a turn was not written")
        return played

    # The evidence with the secret, which a real model never read: refused, as it is in no message, and redacted in the trace.
    # With what makes it a secret, as in `places`: a piece of one alone is K45.
    yield say(said["question"], case.text)
    offered = say(said["paste"], seen)                      # and as the model saw it: offered, and then saved
    yield offered
    if token := _TOKEN.search(offered.shown):
        yield say(f"confirm {token[1]}")
    yield say(said["forget"])
    yield say(said["confirm"])
    yield say(said["question"], seen, holds=True)           # the slot has commands, so the incident is deferred
    for _ in range(4):                                      # until the first turns are in the summary
        yield say(said["paste"], case.text)
    if int(case.id[-3:]) % 2:                               # half of the sessions leave their pages free
        say("/end")


def _traces(played: PlayedTurn) -> list[bytes]:
    return [played.trace.model_dump_json().encode(), *(each.content.encode() for each in played.messages)]


def _output(*candidates: ProfileCandidate | IncidentCandidate, holds: bool = False) -> LLMOutput:
    commands = (ProposedCommand(command="kubectl delete pod payments-0", purpose=""),) if holds else ()
    return LLMOutput(answer="OK.", citations=(), cited_urls=(), commands=commands, coverage="full",
                     memory_candidates=candidates, incident_refs=())


def _ids(name: str, first: int) -> Ids:
    """Of one session, or of one turn: ``first`` keeps its tokens and its incidents apart from the others'."""
    messages, numbers = itertools.count(1), itertools.count(first)
    return replace(
        counted_ids(), message_id=lambda: f"{name}-{next(messages)}", action_id=lambda: f"act-{next(numbers)}",
        token=lambda: f"{next(numbers):04x}", incident_id=lambda: f"inc_{next(numbers):08x}")


# --- what was forgotten (D65) ------------------------------------------------------------------------

# One marker for each place where the user's words are stored; `long` needs pages of its own. No piece of one is in
# another, nor in the schema.
MARKERS = {name: f"MARKER-{number}7f3a" for number, name in enumerate(("fact", "incident", "waiting", "summary", "message", "long"))}


@dataclass(frozen=True)
class Forgotten:
    """The markers found in the bytes: before the user forgets, and after, with and without one more checkpoint."""

    before: set[str]
    after: set[str]


def search_forgotten(config: MemoryConfig, *, purged: bool = False, secure: bool = True) -> Forgotten:
    """A session with a marker in every place, then `/forget all` and `/end`; or ``purged``: `/forget all`, and the
    session is left to expire. ``secure`` False is the control: the same deletions on a connection as it was before D65,
    which proves that the search would find what stays."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "memory.db"
        MemoryStore.open(path).close()
        with MemoryStore.open(path) if secure else _before_d65(path) as store:
            now = _marked_session(store, config)
            before = found_in(MARKERS.values(), files_of(path).values())
            for message in ("/forget all", *(() if purged else ("/end",))):
                now += _MINUTE
                _say(store, config, message, now, _output())
            if purged and store.purge(now + timedelta(days=1)) != 1:
                raise RuntimeError("the session did not expire")
            after = found_in(MARKERS.values(), files_of(path).values())
            checkpoint(path)
            after |= found_in(MARKERS.values(), files_of(path).values())
    return Forgotten(before, after)


class _WithoutVacuum(sqlite3.Connection):
    def execute(self, sql: str, *parameters: object) -> sqlite3.Cursor:
        return super().execute("SELECT 1" if sql == "VACUUM" else sql, *parameters)


def _before_d65(path: Path) -> MemoryStore:
    db = sqlite3.connect(path, autocommit=True, factory=_WithoutVacuum)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA secure_delete = OFF")
    return MemoryStore(db)


def _marked_session(store: MemoryStore, config: MemoryConfig) -> datetime:
    """The time of its last turn."""
    now = START
    store.open_session("s1", _USER, now)
    log = "\n".join(f"line {number} of a long log" for number in range(600))
    fact = ProfileCandidate(kind="profile", key="cluster_version", value="1.31")
    turns = [
        (f"our cluster version is 1.31 {MARKERS['fact']}", _output(fact)),
        (f"payments says {MARKERS['incident']}", _output(_marked("the memory limit", MARKERS["incident"]))),
        ("confirm {token}", _output()),
        (f"{MARKERS['message']} {log}\n{MARKERS['long']}", _output()),
        *[("and then?", _output())] * 4,
        (f"payments also says {MARKERS['waiting']}", _output(_marked("the node", MARKERS["waiting"]))),
    ]
    shown = ""
    for message, output in turns:
        now += _MINUTE
        if "{token}" in message:
            message = message.replace("{token}", _TOKEN.search(shown)[1])
        shown = _say(store, config, message, now, output).shown
    return now


def _marked(root_cause: str, evidence: str) -> IncidentCandidate:
    return IncidentCandidate(kind="incident", service="payments", symptom="it fails", root_cause=root_cause, fix=None,
                             evidence=evidence)


def _say(store: MemoryStore, config: MemoryConfig, message: str, now: datetime, output: LLMOutput) -> PlayedTurn:
    minute = int((now - START) / _MINUTE)
    ids = _ids(f"m{minute}", minute << 8)
    return play_turn(store, "s1", _USER, message, now, output=output, summarize=fixed_summary(MARKERS["summary"]), ids=ids,
                     memory=config.settings, rules=config.rules, patterns=config.patterns)
