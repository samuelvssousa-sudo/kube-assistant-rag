"""Every generated report in data/ is what its generator gives now (D40): none goes stale in silence."""

import re
import shutil
from pathlib import Path

import pytest

from kube_assistant.evals import guard_report, rules_report, secrets_report
from kube_assistant.ingestion import cli as ingestion
from kube_assistant.retrieval import cli as retrieval

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILT_HERE = {"guard_report.md": guard_report, "secrets_report.md": secrets_report}
LATENCY = re.compile(r"^- p95 .*$", re.MULTILINE)       # the only line of the retrieval report that may change


def differences(written: str, built: str) -> list[tuple[str, str]]:
    if written == built:
        return []
    lines = list(zip(written.splitlines(), built.splitlines(), strict=False))
    return [pair for pair in lines if pair[0] != pair[1]] or [("another length", "")]


@pytest.fixture(scope="module")
def rows() -> list[rules_report.Row]:
    return rules_report.rows()


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """What the generators of ingestion and retrieval read, where they may write."""
    for folder in ("config", "docs", "evals", "data"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    return tmp_path


def test_every_report_is_checked_here() -> None:
    checked = {*BUILT_HERE, "rules_report.md", "ingestion_report.md", "retrieval_report.md"}
    assert {path.name for path in DATA.glob("*_report.md")} == checked


@pytest.mark.parametrize("name, module", BUILT_HERE.items(), ids=BUILT_HERE)
def test_the_report_is_up_to_date(name: str, module) -> None:
    assert differences((DATA / name).read_text(encoding="utf-8"), module.build()) == [], f"run: python -m {module.__name__}"


def test_the_ingestion_report_is_up_to_date(copy: Path) -> None:
    if not (ROOT / "data" / "snapshot" / "files").exists():
        pytest.skip("needs the snapshot files, which are not in git: python -m kube_assistant.ingestion fetch")
    assert ingestion.main(["build"], root=copy) == 0
    for name in ("ingestion_report.md", "chunks.jsonl"):
        written, built = ((root / "data" / name).read_text(encoding="utf-8") for root in (ROOT, copy))
        assert differences(written, built) == [], "run: python -m kube_assistant.ingestion build"


@pytest.mark.slow
def test_the_retrieval_report_is_up_to_date(copy: Path) -> None:
    assert retrieval.main(["experiments"], root=copy) == 0
    written, built = (
        LATENCY.sub("", (root / "data" / "retrieval_report.md").read_text(encoding="utf-8")) for root in (ROOT, copy)
    )
    assert differences(written, built) == [], "run: python -m kube_assistant.retrieval experiments"


# --- the report of the rules layer -------------------------------------------------------------------

def test_the_rules_report_and_the_readme_are_up_to_date(rows: list[rules_report.Row]) -> None:
    for path, built in rules_report.files(rows).items():
        assert differences(path.read_text(encoding="utf-8"), built) == [], "run: python -m kube_assistant.evals.rules_report"


def test_every_target_of_both_layers_is_met(rows: list[rules_report.Row]) -> None:
    assert [row for row in rows if not row.met] == []


def test_the_rules_report_is_deterministic(rows: list[rules_report.Row]) -> None:
    assert rules_report.render(rules_report.rows()) == rules_report.render(rows)


def test_a_changed_report_is_found(rows: list[rules_report.Row]) -> None:
    report = rules_report.render(rows)
    assert differences(report.replace("87/87 exact", "86/87 exact"), report)
    assert differences(report + "more\n", report)


@pytest.fixture
def project(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A README and a report of its own, and one row of each layer."""
    readme = "# x\n" + "".join(f"{start}\nold\n{end}\nend\n" for start, end in rules_report.MARKS.values())
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    monkeypatch.setattr(rules_report, "ROOT", tmp_path)
    monkeypatch.setattr(rules_report, "README", tmp_path / "README.md")
    monkeypatch.setattr(rules_report, "REPORT", tmp_path / "rules_report.md")
    monkeypatch.setattr(rules_report, "rows", lambda: [rules_report.Row("R1", "x", "1/1", True, "a.md"), rules_report.Row("M1", "x", "2/2", True, "b.md", "memory")])
    return tmp_path


def test_check_writes_nothing_and_fails_until_the_files_are_written(project: Path) -> None:
    before = (project / "README.md").read_bytes()
    assert rules_report.main(["--check"]) == 1
    assert (project / "README.md").read_bytes() == before and not (project / "rules_report.md").exists()
    assert rules_report.main([]) == 0
    assert rules_report.main(["--check"]) == 0
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "old" not in readme and readme.startswith("# x\n") and readme.endswith("\nend\n")
    first, second = (readme[readme.index(start):readme.index(end)] for start, end in rules_report.MARKS.values())
    assert "R1" in first and "M1" not in first and "M1" in second and "R1" not in second


@pytest.mark.parametrize("arguments", [[], ["--check"]])
def test_a_missed_target_fails(project: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str]) -> None:
    monkeypatch.setattr(rules_report, "rows", lambda: [rules_report.Row("R1", "x", "0/1", False, "a.md")])
    rules_report.main([])
    assert rules_report.main(arguments) == 1
    assert "**missed**" in (project / "rules_report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("layer", rules_report.MARKS)
def test_a_readme_without_the_marks_is_an_error(project: Path, layer: str) -> None:
    readme = project / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8").replace(rules_report.MARKS[layer][1], ""), encoding="utf-8")
    before = readme.read_bytes()
    assert rules_report.main([]) == 1 and readme.read_bytes() == before


def test_the_note_of_method_is_above_the_memory_table_and_in_the_plan(rows: list[rules_report.Row]) -> None:
    """No number of the memory may be read as metric 11 or 12."""
    report = rules_report.render(rows)
    assert report.index("## Memory layer") < report.index(rules_report.METHOD) < report.index("| Precondition of metric 11 |")
    assert rules_report.METHOD in (ROOT / "docs" / "03-evaluation.md").read_text(encoding="utf-8")
    assert not [row.part for row in rows if re.match(r"metric 1[12]", row.part, re.IGNORECASE)]
