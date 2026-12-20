"""What every labeled dataset shares: the dev/test split and unique case ids (evaluation §2.4)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Literal, Protocol

Split = Literal["dev", "test"]
CASE_ID_PATTERN = r"^(dev|test)-\d{3}$"
BURNED_FROM_PATTERN = r"^test-\d{3}$"     # rule 4: a test case read to change the system moves to dev


class SplitCase(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def split(self) -> Split: ...
    @property
    def burned_from(self) -> str | None: ...


def check_id_matches_split(case_id: str, split: Split) -> None:
    """The id prefix makes the split visible in pytest output and in reports."""
    if not case_id.startswith(f"{split}-"):
        raise ValueError(f"case {case_id!r}: id prefix must match split {split!r}")


def check_unique_ids(case_ids: Iterable[str]) -> None:
    duplicates = [case_id for case_id, count in Counter(case_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")


def check_burned_case(case: SplitCase) -> None:
    """A burned case is in dev, under a new id (evaluation §2.4, rule 4)."""
    if case.burned_from and case.split != "dev":
        raise ValueError(f"case {case.id!r}: a burned case belongs to dev")


def check_burned_cases(cases: Iterable[SplitCase]) -> None:
    """And its old test id is gone."""
    cases = list(cases)
    kept = {case.burned_from for case in cases} & {case.id for case in cases}
    if kept:
        raise ValueError(f"burned cases still in test: {sorted(kept)}")
