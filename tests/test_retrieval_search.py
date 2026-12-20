"""The search over a tiny index, with the fake embedding model."""

import ast
import random
from pathlib import Path

import pytest
from retrieval_fakes import CHUNKS, SETTINGS, FakeEmbedder, make_chunk, with_changes

from kube_assistant.retrieval.index import SearchIndex
from kube_assistant.retrieval.search import Retriever
from kube_assistant.retrieval.settings import RetrievalSettings

RETRIEVAL_DIR = Path(__file__).resolve().parents[1] / "src" / "kube_assistant" / "retrieval"


def _retriever(settings: RetrievalSettings = SETTINGS, chunks=CHUNKS) -> Retriever:
    embeddings = FakeEmbedder().embed([chunk.text for chunk in chunks])
    index = SearchIndex(tuple(chunks), embeddings, [], "0" * 64).retokenized(settings.tokenizer)
    return Retriever(index, FakeEmbedder(), settings)


def _ids(result) -> list[str]:
    return [hit.chunk.chunk_id for hit in result.chunks]


def test_an_exact_word_is_found_by_bm25() -> None:
    # The fake model doesn't know `targetPort`.
    hit = _retriever().search("what is targetPort").chunks[0]
    assert hit.chunk.chunk_id == "services:ports:0"
    assert hit.bm25_rank == 1 and hit.bm25_score > 0


def test_a_paraphrase_is_found_by_the_embeddings() -> None:
    # No word in common with the chunk.
    hit = _retriever().search("ram").chunks[0]
    assert hit.chunk.chunk_id == "pods:oom:0"
    assert hit.dense_rank == 1 and hit.bm25_rank is None and hit.bm25_score == 0


def test_a_result_carries_the_chunk_and_the_position_in_each_list() -> None:
    result = _retriever().search("CrashLoopBackOff", top_k=4)
    assert [hit.rank for hit in result.chunks] == [1, 2, 3, 4]
    assert sorted(hit.dense_rank for hit in result.chunks) == [1, 2, 3, 4]
    assert result.chunks[0].chunk == CHUNKS[0]          # url, anchors, feature states, min version
    assert result.chunks[0].score == pytest.approx(2 / 61)


def test_the_same_question_gives_the_same_result_whatever_the_order_of_the_index() -> None:
    same = [make_chunk("copies", f"part-{n}", "Copies\n\nThe same memory text.") for n in range(6)]
    expected = [chunk.chunk_id for chunk in same]       # all tied: ordered by chunk_id
    for seed in range(5):
        shuffled = random.Random(seed).sample(same, len(same))
        assert _ids(_retriever(chunks=shuffled).search("memory", top_k=6)) == expected


def test_top_k_comes_from_the_settings_unless_given() -> None:
    assert len(_retriever().search("memory").chunks) == SETTINGS.top_k
    assert len(_retriever().search("memory", top_k=1).chunks) == 1


@pytest.mark.parametrize(
    ("question", "coverage"),
    [
        ("OOMKilled", "some"),              # both searches
        ("registry refused", "some"),       # only BM25, by its share: two words can't reach min_bm25
        ("ram", "some"),                    # only the embeddings are
    ],
)
def test_one_good_search_is_enough_for_coverage(question: str, coverage: str) -> None:
    assert _retriever().search(question).coverage_code == coverage


def test_coverage_is_none_when_both_searches_are_below_their_thresholds() -> None:
    # Half memory, half image: cosine 0.71 with each, under 0.9; and no word in the index.
    result = _retriever().search("ram download")
    assert result.evidence.identifiers == ()
    assert result.coverage_code == "none"
    assert result.evidence.best_bm25 == 0 and result.evidence.best_dense == pytest.approx(0.707, abs=1e-3)


@pytest.mark.parametrize("name", ["targetPort", "targetport"])
def test_an_identifier_of_the_base_is_enough_for_coverage(name: str) -> None:
    question = f"ram download {name} " + "unknown " * 20            # every score is below its threshold
    result = _retriever().search(question)
    assert result.evidence.identifiers == ("targetPort",)
    assert result.coverage_code == "some"


def test_an_identifier_the_base_does_not_have_is_no_evidence() -> None:
    result = _retriever().search("ram download VirtualService " + "unknown " * 20)
    assert (result.evidence.identifiers, result.coverage_code) == ((), "none")


def test_a_high_bm25_score_is_enough_even_with_many_unknown_words() -> None:
    question = "refused ram download " + "unknown " * 20      # cosine 0.71 at best
    assert _retriever().search(question).coverage_code == "none"
    assert _retriever(with_changes("coverage", min_bm25=0.5)).search(question).coverage_code == "some"


def test_a_question_of_stopwords_only_has_no_lexical_match() -> None:
    result = _retriever().search("why is it?")
    assert (result.evidence.best_bm25, result.evidence.best_bm25_share) == (0, 0)


def test_the_instruction_goes_before_the_question_and_never_before_a_chunk() -> None:
    embedder = FakeEmbedder()
    index = SearchIndex(CHUNKS, embedder.embed([chunk.text for chunk in CHUNKS]), [[]] * 4, "0" * 64)
    Retriever(index, embedder, SETTINGS).search("memory")
    assert embedder.texts == [*(chunk.text for chunk in CHUNKS), "Find: memory"]


@pytest.mark.parametrize("method", ["rrf", "weighted", "bm25", "dense"])
def test_every_fusion_method_finds_an_exact_and_known_word(method: str) -> None:
    assert _ids(_retriever(with_changes("fusion", method=method)).search("OOMKilled"))[0] == "pods:oom:0"


@pytest.mark.parametrize(("query", "top_k"), [(" \n", 5), ("pod", 0)])
def test_a_blank_question_or_no_results_wanted_is_a_caller_error(query: str, top_k: int) -> None:
    with pytest.raises(ValueError):
        _retriever().search(query, top_k)


def test_the_module_knows_nothing_about_the_llm_memory_or_rules() -> None:
    """Architecture §2: retrieval/ depends on the shared types only. The CLI may also use evals/."""
    allowed = ("kube_assistant.retrieval", "kube_assistant.schemas", "kube_assistant.strict_model",
               "kube_assistant.yaml_files")
    for path in RETRIEVAL_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("kube_assistant"):
                extra = ("kube_assistant.evals",) if path.name == "cli.py" else ()
                assert node.module.startswith(allowed + extra), f"{path.name} imports {node.module}"
