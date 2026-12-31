"""What the project has spent, over all its runs (docs/02-architecture.md D93): one line of JSON for each call that was, or
may have been, billed.

``RunBudget`` protects one evaluation run. This protects the money: a call goes out only if what was spent, what is being
spent, and the most that this one can cost fit in the limit. A file that can't be read stops every call: an amount that
nobody knows could be all of it. A file that isn't there is a project that spent nothing.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from pydantic import AwareDatetime, Field, ValidationError

from kube_assistant.schemas.llm import LLMRequest, Purpose, RawResponse, Usage
from kube_assistant.startup_error import StartupError
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

LEDGER = Path("data/llm_spend.jsonl")           # not in git


class Spend(Usage):
    at: AwareDatetime
    provider: str
    model: str
    purpose: Purpose
    cost_usd: float = Field(ge=0, allow_inf_nan=False)
    answered: bool                              # False: no response came, so there are no tokens, and the cost is the most


class Totals(StrictModel):
    calls: int
    unanswered: int
    cost_usd: float


class Ledger:
    """For all the threads of a process. Another process sees each call when it ends, so two of them can go over the limit
    by the calls that they have in the air (D93)."""

    def __init__(self, path: Path, limit_usd: float, *, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.path, self.limit_usd, self._now = path, limit_usd, now
        self._in_the_air, self._lock = 0.0, threading.Lock()

    def reserve(self, highest_usd: float) -> bool:
        """Before a call: False when it may not fit. After True, either ``release`` or ``record``. Raises InvalidFileError
        for a file that can't be read or written."""
        with self._lock:
            if sum(each.cost_usd for each in read_ledger(self.path)) + self._in_the_air + highest_usd > self.limit_usd:
                return False
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.open("a", encoding="utf-8").close()
            except OSError as error:
                raise _not_written(self.path, error) from error
            self._in_the_air += highest_usd
            return True

    def release(self, highest_usd: float) -> None:
        """The provider answered with an error: it wasn't billed."""
        with self._lock:
            self._in_the_air -= highest_usd

    def record(self, request: LLMRequest, highest_usd: float, response: RawResponse | None, cost_usd: float) -> None:
        """The call ended. ``response`` None: it may have been billed, and nobody knows. Raises
        InvalidFileError when the line can't be written: the reservation stays, so this process doesn't forget the call."""
        usage = {} if response is None else {name: getattr(response, name) for name in Usage.model_fields}
        line = Spend(at=self._now(), provider=request.provider, model=request.model, purpose=request.purpose,
                     cost_usd=cost_usd, answered=response is not None, **{"input_tokens": 0, "output_tokens": 0, **usage})
        with self._lock:
            try:
                with self.path.open("a", encoding="utf-8", newline="\n") as file:
                    file.write(line.model_dump_json() + "\n")
            except OSError as error:
                raise _not_written(self.path, error) from error
            self._in_the_air -= highest_usd


def read_ledger(path: Path) -> list[Spend]:
    """Raises InvalidFileError."""
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidFileError(path, f"cannot be read ({type(error).__name__})") from error
    lines, found = content.split("\n"), []
    if lines.pop():
        raise _damaged(path, len(lines) + 1)            # its end is missing: the write was interrupted
    for number, line in enumerate(lines, start=1):
        try:
            found.append(Spend.model_validate_json(line))
        except ValidationError:
            raise _damaged(path, number) from None
    return found


def _not_written(path: Path, error: OSError) -> InvalidFileError:
    return InvalidFileError(path, f"cannot be written ({type(error).__name__})")


def _damaged(path: Path, number: int) -> InvalidFileError:
    return InvalidFileError(path, f"line {number} is not a call", "repair the line by hand, with the cost that the provider's "
                            "page shows: until then no call is made")


def project_spend(root: Path) -> Totals:
    """What the project spent until now. Raises StartupError, with a line to show, for a file that can't be read."""
    try:
        return totals(read_ledger(root / LEDGER))
    except InvalidFileError as error:
        problem = error.message(relative_to=root)
    raise StartupError(problem)


def totals(spent: list[Spend]) -> Totals:
    return Totals(calls=len(spent), unanswered=sum(not each.answered for each in spent),
                  cost_usd=sum(each.cost_usd for each in spent))
