"""Checks on the pasted-content golden set itself, with no detection: do the labels follow the
conventions of its header? Both splits; no system code runs here."""

import json
from pathlib import Path
from typing import get_args

import pytest

from kube_assistant.evals.pasted_cases import PastedCase, PastedTag, load_pasted_dataset
from kube_assistant.schemas.pasted import PastedKind
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_pasted_dataset(ROOT / "evals" / "datasets" / "pasted.yaml")
CASES = {case.id: case for case in DATASET.cases}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_block_is_whole_lines_and_no_blank_ones_at_its_ends(case: PastedCase) -> None:
    for label, span in zip(case.blocks, case.spans, strict=True):
        assert span.start == 0 or case.text[span.start - 1] == "\n"
        assert case.text[span.end:].startswith(("\n", "\r\n")) or span.end == len(case.text)
        lines = label.text.split("\n")
        assert lines[0].strip() and lines[-1].strip() and not label.text.endswith("\r")


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_block_without_an_end_of_its_own_ends_at_a_blank_line_or_at_another_block(case: PastedCase) -> None:
    starts = {span.start for span in case.spans}
    for span in case.spans:
        if span.kind in ("code_block", "json") or PastedTag.KNOWN_LIMIT in case.tags:
            continue
        rest = case.text[span.end:]
        following = rest.split("\n")[1] if "\n" in rest else ""
        assert not following.strip() or span.end + rest.index("\n") + 1 in starts


def test_both_splits_have_enough_cases_and_every_tag_and_kind() -> None:
    for split, minimum in (("dev", 30), ("test", 15)):
        cases = DATASET.split(split)
        assert len(cases) >= minimum
        assert {tag for case in cases for tag in case.tags} == set(PastedTag)
        assert {block.kind for case in cases for block in case.blocks} == set(get_args(PastedKind))


@pytest.mark.parametrize("change, reason", [
    ({"blocks": [{"kind": "log", "text": "nope"}]}, "not in the text"),
    ({}, "`negative` is the tag"),
    ({"blocks": [{"kind": "csv", "text": "a"}]}, "kind"),
], ids=["block", "negative", "kind"])
def test_a_broken_case_names_the_problem(tmp_path: Path, change: dict, reason: str) -> None:
    case = {"id": "dev-001", "split": "dev", "tags": ["fence"], "text": "a", "why": "x", **change}
    path = tmp_path / "pasted.yaml"
    path.write_text(json.dumps({"version": 1, "cases": [case]}), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_pasted_dataset(path)
