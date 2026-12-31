"""The ledger (docs/02-architecture.md D93): what the project spent, and no call that may go over its limit."""

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest

from kube_assistant.llm import spend
from kube_assistant.llm.ledger import LEDGER, Ledger, read_ledger
from kube_assistant.schemas.llm import LLMRequest, Message, RawResponse
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 5, 4, 9, 0, tzinfo=UTC)
ANSWER = RawResponse(text="SECRET-TEXT", finish="stop", input_tokens=900, cached_tokens=100, output_tokens=50, reasoning_tokens=20)


def request(purpose: str = "answer") -> LLMRequest:
    return LLMRequest(provider="openai", model="m", purpose=purpose, reasoning_effort="low", max_output_tokens=10, schema_name="S",
                      json_schema={}, messages=(Message(role="user", content="SECRET-TEXT"),))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / LEDGER


def spent(path: Path, *costs: float, limit: float = 9.0, purpose: str = "answer") -> Ledger:
    ledger = Ledger(path, limit, now=lambda: NOW)
    for cost in costs:
        assert ledger.reserve(cost)
        ledger.record(request(purpose), cost, ANSWER, cost)
    return ledger


def test_a_project_with_no_file_spent_nothing(path: Path) -> None:
    assert read_ledger(path) == [] and Ledger(path, 1.0).reserve(1.0)


def test_each_call_is_a_line_with_no_text(path: Path) -> None:
    spent(path, 0.5, 0.25)
    first, second = read_ledger(path)
    assert (first.at, first.purpose, first.input_tokens, first.cached_tokens, first.output_tokens, first.reasoning_tokens,
            first.cost_usd, first.answered) == (NOW, "answer", 900, 100, 50, 20, 0.5, True)
    assert second.cost_usd == 0.25 and "SECRET-TEXT" not in path.read_text(encoding="utf-8")


def test_what_other_runs_spent_counts(path: Path) -> None:
    spent(path, 0.5, 0.25)
    assert not Ledger(path, 1.0).reserve(0.26) and Ledger(path, 1.0).reserve(0.25)


def test_a_call_in_the_air_counts_until_it_ends(path: Path) -> None:
    ledger = Ledger(path, 1.0)
    assert ledger.reserve(0.6) and not ledger.reserve(0.6)
    ledger.release(0.6)                                             # an error of the provider: not billed
    assert ledger.reserve(0.6)
    ledger.record(request(), 0.6, ANSWER, 0.1)                      # it cost less than the most
    assert ledger.reserve(0.9) and not ledger.reserve(0.01)


def test_many_threads_never_go_over_the_limit(path: Path) -> None:
    ledger, allowed = Ledger(path, 1.0), []

    def call() -> None:
        for _ in range(5):
            if ledger.reserve(0.1):
                allowed.append(1)
                ledger.record(request(), 0.1, ANSWER, 0.1)

    threads = [threading.Thread(target=call) for _ in range(8)]
    [each.start() for each in threads], [each.join() for each in threads]
    assert 9 <= len(allowed) == len(read_ledger(path)) <= 10        # 9: ten times 0.1 is not exactly 1


@pytest.mark.parametrize("damage", ["not json\n", '{"cost_usd": 1}\n', '{"at": "2026-05-04T09:00:00Z", "pro', "\n", "\xff"])
def test_a_damaged_file_stops_every_call(path: Path, damage: str) -> None:
    ledger = spent(path, 0.5)
    with path.open("ab") as file:
        file.write(damage.encode("latin-1"))
    with pytest.raises(InvalidFileError, match="line 2 is not a call|cannot be read") as error:
        ledger.reserve(0.01)
    assert "not json" not in str(error.value)


def test_a_file_that_cannot_be_written_stops_the_call_before_it(tmp_path: Path) -> None:
    (tmp_path / "data").write_text("a file, and not a folder", encoding="utf-8")
    with pytest.raises(InvalidFileError, match="cannot be"):
        Ledger(tmp_path / LEDGER, 1.0).reserve(0.1)


def test_a_line_that_cannot_be_written_after_the_call_is_not_forgotten(path: Path) -> None:
    ledger = Ledger(path, 1.0, now=lambda: NOW)
    assert ledger.reserve(0.6)
    path.unlink()
    path.mkdir()
    with pytest.raises(InvalidFileError, match="cannot be written"):
        ledger.record(request(), 0.6, ANSWER, 0.1)
    path.rmdir()
    assert not ledger.reserve(0.6)


# --- the command ------------------------------------------------------------------------------------------

def test_the_command_shows_the_total_and_each_purpose(path: Path, tmp_path: Path, capsys) -> None:
    (tmp_path / "config").mkdir()
    for name in ("llm.yaml", "secrets.yaml"):
        (tmp_path / "config" / name).write_bytes((ROOT / "config" / name).read_bytes())
    assert spend.main([], tmp_path) == 0
    assert "limit: US$ 9.00, left: US$ 9.000000" in capsys.readouterr().out
    spent(path, 0.5, 0.25)
    ledger = spent(path, 0.125, purpose="summary")
    ledger.reserve(1.0)
    ledger.record(request("summary"), 1.0, None, 1.0)               # nobody knows if it was billed
    assert spend.main([], tmp_path) == 0
    lines = {line.split()[0]: line.split()[1:] for line in capsys.readouterr().out.splitlines() if line}
    assert lines["answer"] == ["2", "0", "1,800", "200", "100", "40", "0.750000"]
    assert lines["summary"] == ["2", "1", "900", "100", "50", "20", "1.125000"] and lines["total"][-1] == "1.875000"
    path.write_text("x\n", encoding="utf-8")
    assert spend.main([], tmp_path) == 1 and "data/llm_spend.jsonl: line 1 is not a call" in capsys.readouterr().out
