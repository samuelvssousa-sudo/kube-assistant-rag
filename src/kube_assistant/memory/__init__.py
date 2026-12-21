"""Short-term session state and long-term profile/incidents (SQLite): docs/02-architecture.md §4.

The other modules import only this package, whose ``__all__`` is the public API. Decisions are pure
functions (``retention``); ``store`` only carries them out, atomically (D37).
"""

from kube_assistant.memory.store import MemoryStore, MemoryStoreError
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

__all__ = ["CONFLICT_REPLIES", "Commit", "MemoryStore", "MemoryStoreError"]
