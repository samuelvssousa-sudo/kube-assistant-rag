"""Short-term session state and long-term profile/incidents (SQLite): docs/02-architecture.md §4.

The other modules import only this package, whose ``__all__`` is the public API. Decisions are pure
functions (``retention``, ``provenance``, ``profile``, ``incidents``); ``store`` only carries them out,
atomically (D37).

A turn: step 1 reads ``store.session`` for its slot. A command of the session (``message.to_run``) goes to
``store.run_command``, and that is the turn. ``load_turn`` is step 2. Step 9 joins ``profile_updates``,
``incident_updates`` and ``summary_update`` in one ``TurnWrite``, for ``store.commit_turn``; a confirmation
goes to ``store.release`` or ``store.cancel``. ``memory_writes`` is its trace. ``store.purge`` runs when a new
session opens, and only frees space: an expired session is already not read, nor written (D59).

The profile in a turn, at step 9: ``check`` each profile candidate against ``store.profile_sources`` and
the current message; ``profile_updates`` turns the decisions into writes and notices; the notices join
the answer (``ProfileUpdate.shown_in``) and the writes go into the turn's ``TurnWrite``.

The incidents, at step 9: ``check_incident`` each incident candidate against ``store.user_messages`` and the current message;
``incident_updates`` gives the slot, the deferred incident and the notice of the turn. Nothing is saved
there: ``store.release`` saves the incident when the user confirms it.
"""

from kube_assistant.memory.incidents import IncidentUpdate, check_incident, incident_updates, relevant_incidents
from kube_assistant.memory.profile import ProfileUpdate, profile_updates
from kube_assistant.memory.provenance import check
from kube_assistant.memory.settings import MemorySettings, load_memory_settings
from kube_assistant.memory.store import MemoryStore, MemoryStoreError
from kube_assistant.memory.summary import Summarize, SummaryUpdate, summary_update
from kube_assistant.memory.turns import load_turn, memory_writes
from kube_assistant.schemas.memory import Commit

# The whole answer of a turn whose writes didn't happen (D42): nothing of the turn is shown or kept.
# A release that another request made first answers as any late `confirm`: "nothing to confirm".
CONFLICT_REPLIES = {
    Commit.SLOT_CHANGED: (
        "This conversation changed in another tab while the answer was being written, so this answer "
        "wasn't shown or saved. Please ask again."
    ),
    Commit.SESSION_GONE: "This session has ended, so nothing was saved. Start a new session to go on.",
}

__all__ = [
    "CONFLICT_REPLIES", "Commit", "IncidentUpdate", "MemorySettings", "MemoryStore", "MemoryStoreError",
    "ProfileUpdate", "Summarize", "SummaryUpdate", "check", "check_incident", "incident_updates",
    "load_memory_settings", "load_turn", "memory_writes", "profile_updates", "relevant_incidents", "summary_update",
]
