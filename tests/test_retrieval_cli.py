"""The commands, from an empty project to the report, with the fake embedding model."""

import shutil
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
    text = "".join(chunk.model_dump_json() + "\n" for chunk in (*CHUNKS, *FILLERS))
    for path in (cli.CHUNKS_PATH, cli.SPLIT_CHUNKS_PATH):
        (tmp_path / path).write_text(text, encoding="utf-8")
    return tmp_path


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


def test_the_test_split_is_refused(root: Path, capsys) -> None:
    _run(root, "index")
    assert _run(root, "eval", "--split", "test") == 1
    assert "held out" in capsys.readouterr().err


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
    assert reports[0] == reports[1]
    for expected in ("BM25 only", "Embeddings only", "## By variant", "## By use case", "### dev-003: ram", "(D16)", "| Leave-one-out |"):
        assert expected in reports[0]
    assert "SECRET" not in reports[0]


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
