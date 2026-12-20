"""The commands, from an empty project to the report, with the fake embedding model."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from retrieval_fakes import CHUNKS, SETTINGS, FakeEmbedder, make_chunk

from kube_assistant.retrieval import cli
from kube_assistant.retrieval.embedder import ModelUnavailableError

ROOT = Path(__file__).resolve().parents[1]


def _case(number: int, question: str, relevant: list[str], split: str = "dev") -> dict:
    return {"id": f"{split}-{number:03d}", "split": split, "use_case": "UC1" if relevant else "UC4",
            "variant": "literal", "question": question, "relevant": relevant}


# Enough chunks about memory to push an unrelated one out of the first five.
FILLERS = tuple(make_chunk("filler", f"part-{n}", "Filler\n\nSome memory.") for n in range(5))
CASES = [
    _case(1, "OOMKilled", ["pods#oom"]),
    _case(2, "the registry says no", ["images#pull"]),
    _case(3, "ram", ["services#ports"]),                # a failure, for the report
    _case(4, "tomato soup", []),
    _case(1, "SECRET TEST QUESTION", ["pods#oom"], split="test"),
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for path in (cli.SETTINGS_PATH, cli.GOLDEN_SET_PATH, cli.CHUNKS_PATH, cli.SPLIT_CHUNKS_PATH):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / cli.SETTINGS_PATH).write_text(yaml.safe_dump(SETTINGS.model_dump()), encoding="utf-8")
    (tmp_path / cli.GOLDEN_SET_PATH).write_text(yaml.safe_dump({"version": 1, "cases": CASES}), encoding="utf-8")
    _write_reviews(tmp_path, [{"id": "dev-003", "verdict": "system_error", "reason": "The search missed it."}])
    text = "".join(chunk.model_dump_json() + "\n" for chunk in (*CHUNKS, *FILLERS))
    for path in (cli.CHUNKS_PATH, cli.SPLIT_CHUNKS_PATH):
        (tmp_path / path).write_text(text, encoding="utf-8")
    return tmp_path


def _write_reviews(root: Path, reviews: list[dict]) -> None:
    (root / cli.REVIEWS_PATH).write_text(yaml.safe_dump({"version": 1, "reviews": reviews}), encoding="utf-8")


def _git(root: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(
        ["git", *identity, *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()


def _commit_all(root: Path) -> str:
    if not (root / ".git").exists():
        (root / ".gitignore").write_text("data/index/\n", encoding="utf-8")
        _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", "state")
    return _git(root, "rev-parse", "HEAD")


def _run(root: Path, *argv: str) -> int:
    return cli.main(list(argv), root=root, embedder=lambda settings, allow_download: FakeEmbedder())


def test_index_then_search(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "index") == 0
    assert _run(root, "search", "OOMKilled", "--top-k", "1") == 0
    output = capsys.readouterr().out
    assert "coverage: some" in output and "1. pods:oom:0" in output and "BM25" in output and "cosine" in output
    assert "2. " not in output


@pytest.mark.parametrize("command", [["search", "pod"], ["eval", "--split", "dev"], ["experiments"]])
def test_without_an_index_every_command_says_what_to_run(root: Path, capsys, command: list[str]) -> None:
    assert _run(root, *command) == 1
    assert "run `python -m kube_assistant.retrieval index`" in capsys.readouterr().err


def test_only_index_may_download_the_model(root: Path) -> None:
    allowed: list[bool] = []

    def factory(settings, *, allow_download: bool) -> FakeEmbedder:
        allowed.append(allow_download)
        return FakeEmbedder()

    for argv in (["index"], ["search", "pod"], ["eval", "--split", "dev"], ["experiments"]):
        assert cli.main(argv, root=root, embedder=factory) == 0
    assert allowed == [True, False, False, False]


def test_a_missing_model_is_a_message(root: Path, capsys) -> None:
    def factory(settings, *, allow_download: bool) -> FakeEmbedder:
        raise ModelUnavailableError("model fake is not on this machine")

    _run(root, "index")
    assert cli.main(["search", "pod"], root=root, embedder=factory) == 1
    assert "not on this machine" in capsys.readouterr().err


def test_eval_prints_the_dev_metrics(root: Path, capsys) -> None:
    _run(root, "index")
    assert _run(root, "eval", "--split", "dev") == 0
    output = capsys.readouterr().out
    assert "dev split, 4 questions" in output and "latency p95" in output


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--split", "test"], "held out"),
        (["--split", "dev", "--milestone", "v0.5"], "held out"),
        (["--split", "test", "--milestone", "final"], "not a milestone"),
    ],
)
def test_the_test_split_runs_only_for_a_milestone(root: Path, capsys, arguments: list[str], message: str) -> None:
    _run(root, "index")
    _commit_all(root)
    assert _run(root, "eval", *arguments) == 1
    assert message in capsys.readouterr().err
    assert not (root / cli.TEST_RUNS_PATH).exists()


def test_a_milestone_runs_the_test_split_once_and_records_it(root: Path, capsys) -> None:
    _run(root, "index")
    commit = _commit_all(root)
    assert _run(root, "eval", "--split", "test", "--milestone", "v0.5") == 0
    assert "SECRET" not in capsys.readouterr().out          # ids only: reading a case is a decision

    (line,) = (root / cli.TEST_RUNS_PATH).read_text(encoding="utf-8").splitlines()
    run = json.loads(line)
    assert (run["milestone"], run["commit"]) == ("v0.5", commit)
    assert run["recall_at_5"] == {"count": 0, "of": 1} and run["failed"] == ["test-001"] and run["burned_cases"] == 0

    _commit_all(root)
    assert _run(root, "eval", "--split", "test", "--milestone", "v0.5") == 1
    assert "already ran for v0.5" in capsys.readouterr().err
    assert _run(root, "eval", "--split", "test", "--milestone", "v1.0") == 0
    assert len((root / cli.TEST_RUNS_PATH).read_text(encoding="utf-8").splitlines()) == 2


def test_a_milestone_needs_everything_committed(root: Path, capsys) -> None:
    _run(root, "index")
    _commit_all(root)
    (root / "change.txt").write_text("x", encoding="utf-8")
    assert _run(root, "eval", "--split", "test", "--milestone", "v0.5") == 1
    assert "uncommitted changes" in capsys.readouterr().err
    assert not (root / cli.TEST_RUNS_PATH).exists()


def test_a_milestone_needs_git(root: Path, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(root.parent))
    _run(root, "index")
    assert _run(root, "eval", "--split", "test", "--milestone", "v0.5") == 1
    assert "git can't tell" in capsys.readouterr().err


def test_a_damaged_log_of_test_runs_stops_the_run(root: Path, capsys) -> None:
    _run(root, "index")
    (root / cli.TEST_RUNS_PATH).write_text("{}\n", encoding="utf-8")
    _commit_all(root)
    assert _run(root, "eval", "--split", "test", "--milestone", "v0.5") == 1
    assert "not a log of test runs" in capsys.readouterr().err


def test_a_label_without_a_section_stops_the_evaluation(root: Path, capsys) -> None:
    _run(root, "index")
    cases = [*CASES, _case(9, "Where?", ["pods#gone"])]
    (root / cli.GOLDEN_SET_PATH).write_text(yaml.safe_dump({"version": 1, "cases": cases}), encoding="utf-8")
    assert _run(root, "eval", "--split", "dev") == 1
    assert "dev-009: pods#gone" in capsys.readouterr().err


def test_the_report_is_deterministic_and_never_shows_test_questions(root: Path) -> None:
    _run(root, "index")
    reports = []
    for _ in range(2):
        assert _run(root, "experiments") == 0
        reports.append((root / cli.REPORT_PATH).read_text(encoding="utf-8"))
    assert _without_latency(reports[0]) == _without_latency(reports[1])
    assert "p95 **" in reports[0] and "**System error.** The search missed it." in reports[0]
    for expected in ("BM25 only", "Embeddings only", "## By variant", "## By use case", "### dev-003: ram", "(D16)", "| Leave-one-out |"):
        assert expected in reports[0]
    assert "SECRET" not in reports[0]


def _without_latency(report: str) -> str:
    return re.sub(r"^- p95 .*$", "", report, flags=re.MULTILINE)


def test_a_corrected_label_shows_the_metric_with_and_without_it(root: Path) -> None:
    _run(root, "index")
    cases = [case | ({"relevant": ["services#ports", "filler#part-0"]} if case["id"] == "dev-003" else {}) for case in CASES]
    (root / cli.GOLDEN_SET_PATH).write_text(yaml.safe_dump({"version": 1, "cases": cases}), encoding="utf-8")
    _write_reviews(
        root, [{"id": "dev-003", "verdict": "incomplete_label", "reason": "It answers.", "added": ["filler#part-0"]}]
    )
    assert _run(root, "experiments") == 0
    report = (root / cli.REPORT_PATH).read_text(encoding="utf-8")
    assert "| **Configured system** | 66.7% (2/3) | 0.0% (0/0) | 100.0% (3/3) |" in report
    assert "## Failed questions (0)" in report


@pytest.mark.parametrize(
    "review",
    [
        {"id": "dev-099", "verdict": "system_error", "reason": "No such case."},
        {"id": "dev-003", "verdict": "incomplete_label", "reason": "Not in the set.", "added": ["pods#oom"]},
    ],
)
def test_a_review_the_golden_set_does_not_reflect_stops_the_report(root: Path, capsys, review: dict) -> None:
    _run(root, "index")
    _write_reviews(root, [review])
    assert _run(root, "experiments") == 1
    assert "doesn't match the golden set" in capsys.readouterr().err


def test_every_failure_in_the_committed_report_has_a_verdict() -> None:
    report = (ROOT / cli.REPORT_PATH).read_text(encoding="utf-8")
    assert "## Failed questions" in report and "Not reviewed yet" not in report


def test_experiments_without_the_split_chunks_say_how_to_make_them(root: Path, capsys) -> None:
    _run(root, "index")
    shutil.rmtree(root / "data" / "experiments")
    assert _run(root, "experiments") == 1
    assert "ingestion chunk --settings" in capsys.readouterr().err


def test_the_committed_report_and_readme_belong_together() -> None:
    """The README shows the experiments table of the report: a new report must reach it."""
    report = (ROOT / cli.REPORT_PATH).read_text(encoding="utf-8")
    table = report[report.index("| Decision |"):].partition("\n\n")[0]
    assert table in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_committed_report_is_about_the_committed_chunks() -> None:
    from kube_assistant.retrieval.index import load_chunks

    _, sha256 = load_chunks(ROOT / cli.CHUNKS_PATH)
    assert sha256[:12] in (ROOT / cli.REPORT_PATH).read_text(encoding="utf-8")
