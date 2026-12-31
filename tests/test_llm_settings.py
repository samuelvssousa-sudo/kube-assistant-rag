"""``config/llm.yaml`` (D68): it holds together, and no key can be in it."""

import ast
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

from kube_assistant.llm import load_llm_settings
from kube_assistant.rules import load_secret_patterns
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "llm.yaml"
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
TEXT = CONFIG.read_text(encoding="utf-8")
PRICES = yaml.safe_load(TEXT)["prices"]
# In pieces, so that no scanner of the repository takes them for real ones.
FAKE_KEYS = {
    "anthropic": "sk-" + "ant-api03-FAKEkeyBODY0001-FAKEkeyBODY_0002",
    "openai": "sk-" + "FAKEkeyBODY0001FAKEkeyBODY0002FAKEkey",
    "openai-project": "sk-" + "proj-FAKEkeyBODY0001FAKEkeyBODY",
    "google": "AI" + "za" + "FAKEkeyBODY0001FAKEkeyBODY0002FAKEk",
    "github": "gh" + "p_" + "FAKEkeyBODY0001FAKEkeyBODY0002FAKEkey",
}


def _load(folder: Path, text: str) -> LLMSettings:
    (folder / "llm.yaml").write_text(text, encoding="utf-8")
    return load_llm_settings(folder / "llm.yaml", PATTERNS)


def test_the_file_loads() -> None:
    settings = load_llm_settings(CONFIG, PATTERNS)
    assert settings.provider == "openai" and settings.api_key_env == "OPENAI_API_KEY"
    assert settings.spend_limit_usd < 10                # what the account has: the code stops first (D93)
    assert settings.worst_case_seconds == 57 <= settings.total_budget_seconds


@pytest.mark.parametrize("change, reason", [
    ({"timeout_seconds": 30}, r"are 93 s, more than total_budget_seconds, 60 s"),
    ({"timeout_seconds": 20}, "63 s"),                          # the calls alone fit, and not with the waits
    ({"retries": 6}, "retries"), ({"retries": -1}, "retries"), ({"retries": 3}, "more than"),
    ({"provider": "acme"}, "provider"), ({"model": ""}, "model"), ({"model": "a b"}, "model"),
    ({"reasoning_effort": "minimal"}, "reasoning_effort"), ({"temperature": 0}, "temperature"),
    ({"spend_limit_usd": 0}, "spend_limit_usd"), ({"spend_limit_usd": float("inf")}, "spend_limit_usd"),
    ({"timeout_seconds": 0}, "timeout_seconds"), ({"total_budget_seconds": float("inf")}, "total_budget_seconds"),
    ({"max_output_tokens": 0}, "max_output_tokens"), ({"run_budget_usd": 0}, "run_budget_usd"),
    ({"prices": {**PRICES, "input": -1}}, "prices.input"), ({"prices": {**PRICES, "output": 0}}, "needs its prices"),
    ({"prices": {name: value for name, value in PRICES.items() if name != "checked_on"}}, "prices.checked_on"),
    ({"api_key_env": "my-key"}, "api_key_env"), ({"key": "x"}, "key"),
])
def test_a_file_that_makes_no_sense_is_refused(tmp_path: Path, change: dict, reason: str) -> None:
    with pytest.raises(InvalidFileError, match=reason):
        _load(tmp_path, yaml.safe_dump({**yaml.safe_load(TEXT), **change}))


def test_the_exact_budget_is_enough(tmp_path: Path) -> None:
    assert _load(tmp_path, TEXT.replace("timeout_seconds: 18", "timeout_seconds: 19")).worst_case_seconds == 60
    assert _load(tmp_path, TEXT.replace("retries: 2 ", "retries: 0 ")).worst_case_seconds == 18


@pytest.mark.parametrize("key", FAKE_KEYS.values(), ids=FAKE_KEYS.keys())
@pytest.mark.parametrize("place", [
    ("model: gpt-6-luna", "model: {key}"),
    ("api_key_env: OPENAI_API_KEY", "api_key_env: {key}"),
    ("run_budget_usd: 2.00", "run_budget_usd: 2.00\napi_key: {key}"),
    ("version: 1", "version: 1    # my key: {key}"),                    # YAML doesn't even give the comments
    ("version: 1", "version: 1\n  '{key}"),                             # and here it can't be parsed
], ids=["model", "name-of-the-variable", "new-field", "comment", "broken-yaml"])
def test_a_key_pasted_in_the_file_is_refused_and_not_repeated(tmp_path: Path, key: str, place: tuple[str, str]) -> None:
    old, new = place
    assert TEXT.count(f"\n{old}") == 1
    with pytest.raises(InvalidFileError, match=r"has a secret \(line \d+\)") as error:
        _load(tmp_path, TEXT.replace(f"\n{old}", "\n" + new.format(key=key)))
    assert "revoke" in str(error.value) and key[:12] not in str(error.value)


def test_a_key_that_r4_does_not_know_is_not_repeated_either(tmp_path: Path) -> None:
    unknown = "unknownprovider0001 bodybodybody"
    for old in ("model: gpt-6-luna", "api_key_env: OPENAI_API_KEY"):
        with pytest.raises(InvalidFileError) as error:
            _load(tmp_path, TEXT.replace(old, f"{old.partition(':')[0]}: {unknown}"))
        assert "unknownprovider" not in str(error.value)


@pytest.mark.parametrize("content", [None, b"\xff\xfe"], ids=["missing", "not-utf8"])
def test_a_file_that_cannot_be_read_is_a_message(tmp_path: Path, content: bytes | None) -> None:
    if content is not None:
        (tmp_path / "llm.yaml").write_bytes(content)
    with pytest.raises(InvalidFileError, match="cannot be read"):
        load_llm_settings(tmp_path / "llm.yaml", PATTERNS)


def test_the_file_of_the_key_is_not_in_git() -> None:
    lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert {"chaves.env", "*.env"} <= set(lines)
    assert not [line for line in lines if line.startswith("!") and fnmatch("chaves.env", line[1:])]


def test_the_settings_never_read_the_environment() -> None:
    for name in ("schemas/llm_settings.py", "llm/settings.py"):
        tree = ast.parse((ROOT / "src" / "kube_assistant" / name).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom) for alias in node.names}
        assert not imported & {"os", "environ", "getenv", "dotenv"}
