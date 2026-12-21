"""How long a session is kept (docs/02-architecture.md §4, D43). Pure: the clock is an argument.

A session goes on ``/end``, after ``IDLE`` without a turn, or ``LONGEST`` after it started, whichever
comes first, and its messages, summary, pending action and deferred incident go with it. The profile and
the incidents are the user's, not the session's: they stay until ``/forget``.

At exactly 24 hours, or 7 days, the session is gone, as a pending action is at exactly 10 minutes. A
time after ``now`` (a clock that went back, or another process a microsecond ahead) is not a reason to
delete: the session still goes at its 7 days, measured from a time that was written once.
"""

from __future__ import annotations

from datetime import datetime, timedelta

IDLE = timedelta(hours=24)
LONGEST = timedelta(days=7)


def expired(started_at: datetime, updated_at: datetime, now: datetime) -> bool:
    """Whether a session started at ``started_at``, whose last turn was at ``updated_at``, is gone."""
    idle_until, started_until = cutoffs(now)
    return updated_at <= idle_until or started_at <= started_until


def cutoffs(now: datetime) -> tuple[datetime, datetime]:
    """The last ``updated_at`` and the last ``started_at`` that are gone at ``now``: the store asks SQL."""
    return now - IDLE, now - LONGEST
