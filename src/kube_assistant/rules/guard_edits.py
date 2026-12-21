"""How the output guard changes a text: every check proposes edits, and they are applied once (D28).

An edit is a span of the original text, what replaces it, and its event. Edits come from one
reading (``answer_text``), so they nest: a link or a marker inside a sentence, a code span inside a
sentence. **The edit that contains another wins the text, and both events are kept**, so the
count of each reason doesn't depend on which check ran first, and configuration B records what A
records. On exactly the same span, the order of ``_RANK`` decides which placeholder the user reads:
R1 first. An edit that overlaps another without containing it can't come from one reading: it is
a bug, and the turn is aborted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from kube_assistant.schemas.guard import GuardEvent, GuardReason

# In prose only (code is blanked out before): `[3]` after a word is an index, `[3](` a link.
CITATION_MARKER = re.compile(r"(?<!\w)\[(\d{1,4})\](?!\()")
INCIDENT_MARKER = re.compile(r"\[(inc_[A-Za-z0-9_-]+)\]")

_RANK = {
    GuardReason.CLUSTER_ADMIN: 0, GuardReason.NEEDS_CONFIRMATION: 0, GuardReason.OVER_GROUP_LIMIT: 0,
    GuardReason.URL_NOT_IN_SOURCES: 0, GuardReason.UNKNOWN_INCIDENT: 1, GuardReason.UNSUPPORTED_VERSION: 2,
    GuardReason.URL_WRITTEN_BY_MODEL: 3, GuardReason.ORPHAN_MARKER: 4,
}


class GuardFailure(RuntimeError):
    """The guard can't stand behind its answer: a bug in the guard. The turn is aborted (§3.7)."""


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: str
    event: GuardEvent


def apply_edits(text: str, edits: Iterable[Edit]) -> str:
    kept: list[Edit] = []
    for edit in sorted(edits, key=lambda edit: (edit.start, -edit.end, _RANK[edit.event.reason])):
        if kept and edit.start < kept[-1].end:
            if edit.end > kept[-1].end:
                raise GuardFailure(f"two edits overlap and neither contains the other: {edit.event.detail!r}")
            continue                                        # inside a kept edit: its event stays, not its text
        kept.append(edit)
    parts, position = [], 0
    for edit in kept:
        parts += [text[position:edit.start], edit.replacement]
        position = edit.end
    return "".join([*parts, text[position:]])
