"""The golden prompts (D83): the files of tests/golden/context/ are what the code writes, byte by byte."""

from pathlib import Path

import pytest

from kube_assistant.context import golden


def test_the_files_are_what_the_model_reads() -> None:
    assert golden.problems() == [], "read the change, then: python -m kube_assistant.context.golden --update"


def test_the_cases_show_what_they_are_for() -> None:
    cases = golden.cases()
    assert set(cases) >= {"question", "pasted_log", "profile_and_incident", "summary_and_window", "version_facts",
                          "over_budget", "injection", "portuguese"}
    cut = cases.pop("over_budget").trace
    assert cut.dropped_turns and golden.RESOURCES.chunk_id in cut.dropped_chunk_ids
    assert all(not each.trace.dropped_turns and not each.trace.dropped_chunk_ids for each in cases.values())
    assert "older: this task can't be used there" in cases["version_facts"].messages[1].content


def test_only_the_explicit_command_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    golden.update(tmp_path)
    assert golden.problems(tmp_path) == []
    (tmp_path / "question.txt").write_bytes(b"changed")
    (tmp_path / "gone.txt").write_bytes(b"of an old case")
    assert golden.problems(tmp_path) == ["gone.txt", "question.txt"]
    monkeypatch.setattr(golden, "problems", lambda: ["question.txt"])
    written = []
    monkeypatch.setattr(golden, "update", lambda: written.append(1))
    assert golden.main([]) == 1 and written == []
    assert golden.main(["--update"]) == 0 and written == [1]
    assert capsys.readouterr().out == "different: question.txt\nupdated: question.txt\n"
