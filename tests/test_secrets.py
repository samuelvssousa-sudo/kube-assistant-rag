"""The redaction of step 1b (rules/secrets.py), on the dev split of its golden set and on its contract."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from test_secret_dataset import DATASET
from timing import GROWTH_BOUND, growth, relative

from kube_assistant.evals.secret_cases import leaked
from kube_assistant.rules.secrets import SecretPatterns, load_secret_patterns, redact
from kube_assistant.schemas.secret import SecretFinding
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "secrets.yaml"
DEV = DATASET.split("dev")
dev_case = pytest.mark.parametrize("case", DEV, ids=[case.id for case in DEV])


@pytest.fixture(scope="module")
def patterns() -> SecretPatterns:
    return load_secret_patterns(CONFIG)


# --- the golden set, dev split ---------------------------------------------------------------------

@dev_case
def test_the_redaction_matches_the_label(case, patterns) -> None:
    result = redact(case.text, patterns)
    expected = case.expected.text if case.expected else case.text
    assert result.text == expected
    assert tuple(finding.kind for finding in result.findings) == (case.expected.kinds if case.expected else ())


@dev_case
def test_no_seeded_secret_leaks(case, patterns) -> None:
    assert leaked(case.secrets, redact(case.text, patterns).text) == []


@dev_case
def test_the_findings_rebuild_the_text(case, patterns) -> None:
    # The positions are in the original text, and nothing outside them changed.
    result = redact(case.text, patterns)
    rebuilt, last = [], 0
    for finding in result.findings:
        rebuilt += [case.text[last:finding.start], f"[REDACTED:{finding.kind}]"]
        last = finding.end
    assert "".join([*rebuilt, case.text[last:]]) == result.text


@dev_case
def test_redaction_is_idempotent(case, patterns) -> None:
    once = redact(case.text, patterns)
    twice = redact(once.text, patterns)
    assert twice.text == once.text and twice.findings == ()


@dev_case
def test_redaction_is_deterministic(case, patterns) -> None:
    assert redact(case.text, patterns) == redact(case.text, patterns)


# --- contract ---------------------------------------------------------------------------------------

def test_a_finding_holds_no_value_and_no_hash() -> None:
    # D27: the kind and where it was, nothing derived from the value.
    assert set(SecretFinding.model_fields) == {"kind", "start", "end"}


def test_findings_are_ordered_and_do_not_overlap() -> None:
    from kube_assistant.schemas.secret import Redaction

    a, b = SecretFinding(kind="cloud_key", start=0, end=5), SecretFinding(kind="cloud_key", start=3, end=9)
    with pytest.raises(ValidationError):
        Redaction(text="x", findings=(a, b))
    with pytest.raises(ValidationError):
        Redaction(text="x", findings=(SecretFinding(kind="cloud_key", start=6, end=9), a))
    with pytest.raises(ValidationError):
        SecretFinding(kind="cloud_key", start=4, end=4)


def test_counts_are_by_kind_for_the_trace(patterns) -> None:
    result = redact("AKIAFAKEFAKEFAKE0000 password=FAKE-pass-x1 AKIAFAKEFAKEFAKE0001", patterns)
    assert result.counts == {"cloud_key": 2, "password_assignment": 1}
    assert redact("nothing here", patterns).counts == {}


def test_an_error_inside_redact_is_not_swallowed(patterns, monkeypatch) -> None:
    # Fail closed (architecture §3.7): the turn aborts; the text never leaves half redacted.
    import kube_assistant.rules.secrets as secrets

    def broken(*args, **kwargs):
        raise RuntimeError("detector failed")

    monkeypatch.setattr(secrets, "_private_keys", broken)
    with pytest.raises(RuntimeError):
        redact("-----BEGIN PRIVATE KEY-----", patterns)


# --- configuration -----------------------------------------------------------------------------------

BAD_CONFIGS = {
    "invalid-regex": ({"regex": "(?P<value>(unclosed"}, "invalid regular expression"),
    "unknown-kind": ({"kind": "api_token"}, "kind"),
    "no-value-group": ({"regex": "AKIA[A-Z0-9]{16}"}, "value"),
    "unknown-fragment": ({"regex": "{nowhere}(?P<value>x)"}, "nowhere"),
}


@pytest.mark.parametrize("change, words", BAD_CONFIGS.values(), ids=BAD_CONFIGS.keys())
def test_a_bad_configuration_is_refused_at_load(tmp_path, change, words) -> None:
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data["patterns"][0] = {**data["patterns"][0], **change}
    path = tmp_path / "secrets.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        load_secret_patterns(path)
    message = error.value.message()                         # what the command line prints
    assert "\n" not in message and words in message and data["patterns"][0]["name"] in message


# --- cost --------------------------------------------------------------------------------------------

# Shapes that make a regex backtrack: 1 MB of each must cost about what 1 MB of ordinary text does
# (0.4 to 1.6 times when written, under a second on the reference machine). A ratio and not seconds,
# so a slower machine doesn't fail it; catastrophic backtracking or a quadratic walk costs tens to
# thousands of times more (the quadratic `_value` took 73 s for 1 MB), far past the bound of 3.
ORDINARY = (
    "The Deployment rolls out a new ReplicaSet and scales the old one down; check the events of the Pod "
    "with kubectl describe pod web-7d4 -n shop when it stays Pending. "
) * 7_000                                                            # cut to the length of each shape
ADVERSARIAL = {
    "password-repeated": "password=" * 120_000,
    "begin-without-end": "-----BEGIN PRIVATE KEY-----\n```\n" * 32_000,
    "one-huge-line": "a" * 1_000_000,
    "dotted-word": "a." * 500_000,
    "jwt-prefixes": "eyJ-" * 250_000,
    "url-prefixes": "a://b:" * 170_000,
    "quotes": '"password": "' * 77_000,
    "docker-logins": "docker login " * 77_000,
    "curl-users": "curl -u " * 125_000,
}
# A real secret every 11 to 35 bytes, all of them redacted: the cost is per secret found (about
# 20 µs on the reference machine, so 1 to 2 s per MB of these). What matters is that it stays linear:
# a quadratic walk (values on the line below their key, once) gives 16 for 4 times the text, not 4.
DENSE = {
    "secret-kinds": "kind: Secret\ndata:\n  a: b\n" * 5_000,
    "json-objects": '{"kind":"Secret","data":{"a":"b"}}' * 3_750,
    # Values on the line below their key: once quadratic (each key copied the rest of the lines).
    "values-below": "kind: Secret\ndata:\n" + "  k:\n    v\n" * 5_000,
    "users-values-below": "users:\n" + "  token:\n    v\n" * 4_000,
}


@pytest.mark.parametrize("text", ADVERSARIAL.values(), ids=ADVERSARIAL.keys())
def test_a_megabyte_of_adversarial_text_costs_about_as_much_as_ordinary_text(text, patterns) -> None:
    assert len(text) >= 900_000
    assert not redact(ORDINARY, patterns).findings                      # the cost of reading, not redacting
    assert relative(lambda value: redact(value, patterns), text, ORDINARY[:len(text)]) < 3


@pytest.mark.parametrize("text", DENSE.values(), ids=DENSE.keys())
def test_dense_secrets_cost_grows_linearly(text, patterns) -> None:
    assert growth(lambda value: redact(value, patterns), text, text * 4) < GROWTH_BOUND


def test_a_message_with_secrets_costs_about_as_much_as_ordinary_text(patterns) -> None:
    # 4 KB with 11 secrets: 1.2 to 2.6 times 4 KB of ordinary text when measured, on a busy CPU too. One
    # call takes a millisecond or two, which is mostly noise, so each measurement is of ten.
    message = "\n".join(case.text for case in DEV)[:4096]
    assert redact(message, patterns).findings

    def ten_times(text: str) -> None:
        for _ in range(10):
            redact(text, patterns)

    assert relative(ten_times, message, ORDINARY[:len(message)], runs=5) < 5


def test_the_marks_are_fixed(patterns) -> None:
    # No length, prefix or suffix of the value (evaluation §5: not even in part).
    text = redact("password=FAKE-short and password=FAKE-much-longer-value", patterns).text
    assert re.findall(r"\[REDACTED:[a-z_]+\]", text) == ["[REDACTED:password_assignment]"] * 2
