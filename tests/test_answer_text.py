"""The one reading of an answer that every check of the output guard uses (rules/answer_text.py)."""

import pytest

from kube_assistant.rules.answer_text import read_answer


def sentences(text: str) -> list[str]:
    return [text[sentence.start:sentence.end] for sentence in read_answer(text).sentences]


@pytest.mark.parametrize(("text", "expected"), [
    ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
    # A dot that isn't followed by a blank doesn't end a sentence: versions, domains, numbers.
    ("Use v1.31.4 or 1.5 CPU at kubernetes.io/docs. Done.", ["Use v1.31.4 or 1.5 CPU at kubernetes.io/docs.", "Done."]),
    ("Pick one, e.g. a Deployment, i.e. not a bare Pod. Then apply it.",
     ["Pick one, e.g. a Deployment, i.e. not a bare Pod.", "Then apply it."]),
    # A paragraph goes on across a line break, and ends at a blank line.
    ("First line\ngoes on. Second\n\nThird", ["First line\ngoes on.", "Second", "Third"]),
    ("| Field | Value |\n|---|:-:|\n| `a|b` | x. y |", ["Field", "Value", "`a|b`", "x. y"]),
    ("- one. still one\n  - nested item\n1. numbered", ["one. still one", "nested item", "numbered"]),
    ("> quoted. still quoted\n## Title. here", ["quoted. still quoted", "Title. here"]),
], ids=["punctuation", "dots-inside", "abbreviations", "paragraphs", "table", "lists", "quote-heading"])
def test_what_a_sentence_is(text: str, expected: list[str]) -> None:
    assert sentences(text) == expected


def test_a_dot_inside_inline_code_doesnt_end_the_sentence() -> None:
    text = "Run ``kubectl get pods. -A`` and `x.y` now. Next."
    reading = read_answer(text)
    assert sentences(text) == ["Run ``kubectl get pods. -A`` and `x.y` now.", "Next."]
    assert [text[code.start:code.end] for code in reading.sentences[0].code] == ["``kubectl get pods. -A``", "`x.y`"]
    assert [text[code.content_start:code.content_end] for code in reading.sentences[0].code] == ["kubectl get pods. -A", "x.y"]


def test_a_backtick_run_closes_only_at_a_run_of_the_same_length() -> None:
    text = "A ``span with ` inside`` and a lone ` here."
    assert [text[code.start:code.end] for code in read_answer(text).sentences[0].code] == ["``span with ` inside``"]


@pytest.mark.parametrize(("text", "language", "lines"), [
    ("Look:\n\n```bash\nkubectl get pods\nkubectl get nodes\n```\n\nDone.", "bash", ["kubectl get pods", "kubectl get nodes"]),
    ("```\nNAME   READY\n```", "", ["NAME   READY"]),
    ("~~~ Console extra\n$ k get pods\n~~~", "console", ["$ k get pods"]),
    ("````md\n```\ninner\n```\n````", "md", ["```", "inner", "```"]),
    ("Remove it:\n\n```bash\nkubectl delete pod web", "bash", ["kubectl delete pod web"]),       # never closed
    ("```sh\r\nls\r\n```", "sh", ["ls"]),
], ids=["shell", "no-language", "tilde-and-info", "longer-fence", "unclosed", "crlf"])
def test_code_blocks(text: str, language: str, lines: list[str]) -> None:
    (block,) = read_answer(text).blocks
    assert block.language == language
    assert [text[start:end] for start, end in block.lines] == lines


def test_code_is_not_prose() -> None:
    text = "Run `kubectl delete pod x` now.\n\n```bash\nkubectl drain node-1\n```\nEnd."
    reading = read_answer(text)
    assert "kubectl" not in reading.prose
    assert len(reading.prose) == len(text)
    assert reading.prose.count("\n") == text.count("\n")
    assert sentences(text) == ["Run `kubectl delete pod x` now.", "End."]


def test_sentence_at_finds_the_sentence_of_a_position() -> None:
    text = "One [1]. Two [2]."
    reading = read_answer(text)
    assert text[reading.sentence_at(text.index("[2]")).start:] == "Two [2]."
    assert reading.sentence_at(text.index(" Two")) is None
