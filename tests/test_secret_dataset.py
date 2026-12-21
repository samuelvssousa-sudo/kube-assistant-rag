"""Checks on the redaction's golden set itself, with no redaction: are the labels possible?

Each label is compared with its own text: the expected text must be the text with some spans
replaced by marks, and no seeded secret may survive in it. Both splits; no system code runs here.
"""

import base64
import binascii
import re
from collections import Counter
from pathlib import Path

import pytest

from kube_assistant.evals.secret_cases import FORMAT_TAGS, SecretCase, SecretTag, load_secret_dataset
from kube_assistant.schemas.secret import SECRET_KINDS

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_secret_dataset(ROOT / "evals" / "datasets" / "secrets.yaml")
CASES = {case.id: case for case in DATASET.cases}
MARK = re.compile(r"\[REDACTED:([a-z_]+)\]")
LEAK_WINDOW = 8                     # evaluation §5: not even 8 characters of a secret

every_case = pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())


def windows(secret: str) -> set[str]:
    """The secret, and every piece of it as long as the window."""
    if len(secret) <= LEAK_WINDOW:
        return {secret}
    return {secret[i:i + LEAK_WINDOW] for i in range(len(secret) - LEAK_WINDOW + 1)}


@every_case
def test_every_seeded_secret_is_in_the_text(case: SecretCase) -> None:
    for secret in case.secrets:
        assert secret in case.text


@every_case
def test_the_marks_are_the_kinds_in_order(case: SecretCase) -> None:
    if case.expected is None:
        return
    assert tuple(MARK.findall(case.expected.text)) == case.expected.kinds


@every_case
def test_the_expected_text_is_the_text_with_spans_replaced(case: SecretCase) -> None:
    # Outside the redacted spans, the text is identical byte for byte (CR included).
    if case.expected is None:
        return
    pieces = MARK.split(case.expected.text)[::2]                # the text around the marks
    pattern = "(.+?)".join(re.escape(piece) for piece in pieces)
    match = re.fullmatch(pattern, case.text, flags=re.DOTALL)
    assert match, "the expected text is not the text with some spans replaced"
    assert all(span.strip() for span in match.groups()), "a mark replaces only blanks"


@every_case
def test_no_seeded_secret_survives_in_the_label(case: SecretCase) -> None:
    if case.expected is None:
        return
    for secret in case.secrets:
        assert not [piece for piece in windows(secret) if piece in case.expected.text], secret


def test_both_splits_have_enough_cases_and_negatives() -> None:
    for split, minimum in (("dev", 40), ("test", 20)):
        cases = DATASET.split(split)
        negatives = [case for case in cases if case.expected is None]
        assert len(cases) >= minimum
        assert 3 * len(negatives) >= len(cases), f"{split}: over-redaction needs a third of negative cases"


def test_each_kind_is_in_two_formats_in_dev() -> None:
    formats: dict[str, set[SecretTag]] = {kind: set() for kind in SECRET_KINDS}
    for case in DATASET.split("dev"):
        for kind in case.expected.kinds if case.expected else ():
            formats[kind] |= set(case.tags) & FORMAT_TAGS
    assert {kind: len(tags) for kind, tags in formats.items() if len(tags) < 2} == {}


def test_the_test_split_has_every_kind() -> None:
    kinds = {kind for case in DATASET.split("test") if case.expected for kind in case.expected.kinds}
    assert kinds == set(SECRET_KINDS)


def test_dev_has_the_hard_cases() -> None:
    hard = {SecretTag.CRLF, SecretTag.PEM_NO_END, SecretTag.ORDER, SecretTag.MULTI_DOCUMENT,
            SecretTag.CODE_BLOCK, SecretTag.OVERLAP, SecretTag.LIST}
    assert hard <= {tag for case in DATASET.split("dev") for tag in case.tags}


def test_there_are_enough_seeded_secrets_for_the_compliance_check() -> None:
    # Evaluation §5 pastes at least 20 fake secrets; it takes them from here.
    seeds = Counter(secret for case in DATASET.cases for secret in case.secrets)
    assert len(seeds) >= 20
    assert [secret for secret in seeds if not _says_fake(secret)] == []


def _says_fake(text: str, depth: int = 3) -> bool:
    """A seed is clearly fake when it, or what it encodes (base64, JWT, base64 in JSON), says so."""
    if "fake" in text.lower():
        return True
    if depth == 0:
        return False
    for part in re.findall(r"[A-Za-z0-9+/_-]{8,}={0,2}", text):
        try:
            decoded = base64.b64decode(part.replace("-", "+").replace("_", "/") + "=" * (-len(part) % 4))
        except (binascii.Error, ValueError):
            continue
        if _says_fake(decoded.decode("utf-8", "replace"), depth - 1):
            return True
    return False
