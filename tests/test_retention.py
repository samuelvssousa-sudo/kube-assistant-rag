"""memory/retention.py: when a session is gone (§4, D43). The store's purge is checked against it."""

from datetime import timedelta

import pytest
from memory_helpers import START

from kube_assistant.memory.retention import IDLE, LONGEST, cutoffs, expired

TICK = timedelta(microseconds=1)
NOW = START + timedelta(days=30)


@pytest.mark.parametrize("started_ago, idle_for, gone", [
    (timedelta(hours=1), timedelta(0), False),
    (IDLE + timedelta(hours=1), IDLE, True),                  # at exactly 24 hours, as at exactly 10 minutes
    (IDLE + timedelta(hours=1), IDLE - TICK, False),
    (LONGEST, timedelta(0), True),                            # active, but 7 days old
    (LONGEST - TICK, timedelta(0), False),
    (LONGEST + timedelta(days=300), timedelta(0), True),
    (timedelta(hours=1), -timedelta(hours=2), False),         # a time after now is not a reason
    (-timedelta(hours=1), -timedelta(hours=2), False),
])
def test_the_edges(started_ago: timedelta, idle_for: timedelta, gone: bool) -> None:
    assert expired(NOW - started_ago, NOW - idle_for, NOW) is gone


def test_the_cutoffs_are_the_last_times_that_are_gone() -> None:
    idle_until, started_until = cutoffs(NOW)
    assert expired(NOW, idle_until, NOW) and not expired(NOW, idle_until + TICK, NOW)
    assert expired(started_until, NOW, NOW) and not expired(started_until + TICK, NOW, NOW)


def test_the_limits_are_those_of_the_architecture() -> None:
    assert (IDLE, LONGEST) == (timedelta(hours=24), timedelta(days=7))
