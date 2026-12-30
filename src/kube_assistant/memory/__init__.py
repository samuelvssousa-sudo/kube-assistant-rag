"""Short-term session state and long-term profile/incidents (SQLite): docs/02-architecture.md §4.

The other modules import only this package, whose ``__all__`` is the public API: what a turn needs, and
``MemoryStoreError``, for whoever opens the database. Decisions are pure functions; ``MemoryStore`` only carries them
out, atomically (D37). ``load_memory_settings`` reads the configuration once, at startup.

A conversation starts with ``MemoryStore.purge``, which only frees space (D59), and ``MemoryStore.open_session``. Then,
in each turn (the steps of §3, as ``orchestrator/turn.py`` runs them):

* **Step 1, preprocess.** ``MemoryStore.session`` gives the state, whose slot `rules/` reads the message with. None: the
  session ended, expired or is another user's, and ``conflict_reply`` is the answer. A session command goes to
  ``MemoryStore.run_command``, whose reply is the whole turn. A confirmation goes to ``MemoryStore.release`` or
  ``MemoryStore.cancel``; any other message with a fixed reply, to ``MemoryStore.commit_turn``.
* **Step 2, load.** ``load_turn``: the profile, the incidents, the window, the summary, and the turns to summarize.
  ``without_memory`` stands for all of it when the database can't be read (§3.7).
* **Step 3, query.** ``referred_incidents``: which of the loaded incidents the message is about.
* **Step 8, guard.** The incidents and the cluster version that ``load_turn`` gave are all that an answer may cite.
* **Step 9, decide.** ``check`` judges each profile candidate against ``MemoryStore.profile_sources`` and the current
  message, and ``profile_updates`` makes the writes and the notices. ``check_incident`` judges each incident against
  ``MemoryStore.user_messages`` and the current message, and ``incident_updates`` says who gets the slot, with what
  ``MemoryStore.incidents`` has. ``summary_update`` calls the ``Summarize`` it is given.
* **The write.** ``MemoryStore.commit_turn``: all of the turn, or none. Its ``Commit`` says which, ``conflict_reply``
  what the user reads when it is none, and ``memory_writes`` is the trace.
"""

from kube_assistant.memory.incidents import check_incident, incident_updates, referred_incidents
from kube_assistant.memory.profile import profile_updates
from kube_assistant.memory.provenance import check
from kube_assistant.memory.settings import MemorySettings, load_memory_settings
from kube_assistant.memory.store import MemoryStore, MemoryStoreError
from kube_assistant.memory.summary import Summarize, summary_update
from kube_assistant.memory.turns import conflict_reply, load_turn, memory_writes, without_memory
from kube_assistant.schemas.memory import Commit

__all__ = [
    "Commit", "MemorySettings", "MemoryStore", "MemoryStoreError", "Summarize", "check", "check_incident",
    "conflict_reply", "incident_updates", "load_memory_settings", "load_turn", "memory_writes", "profile_updates",
    "referred_incidents", "summary_update", "without_memory",
]
