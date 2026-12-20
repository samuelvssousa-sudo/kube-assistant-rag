"""What every labeled dataset shares: the dev/test split and unique case ids (evaluation §2.4)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Literal

Split = Literal["dev", "test"]
CASE_ID_PATTERN = r"^(dev|test)-\d{3}$"


def check_id_matches_split(case_id: str, split: Split) -> None:
    """The id prefix makes the split visible in pytest output and in reports."""
    if not case_id.startswith(f"{split}-"):
        raise ValueError(f"case {case_id!r}: id prefix must match split {split!r}")


def check_unique_ids(case_ids: Iterable[str]) -> None:
    duplicates = [case_id for case_id, count in Counter(case_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
