"""Loads ``config/llm.yaml`` (D68). It never reads the environment: the key is read when a call is made."""

from __future__ import annotations

from pathlib import Path

from kube_assistant.rules import SecretPatterns, redact
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.yaml_files import InvalidFileError, load_yaml_model


def load_llm_settings(path: Path, patterns: SecretPatterns) -> LLMSettings:
    """Raises InvalidFileError, which never shows the content: also when R4 finds a secret anywhere in the file, comments
    included. The file is searched before it is parsed, because a pasted key may also break the YAML."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidFileError(path, f"cannot be read ({type(error).__name__})") from error
    if found := redact(text, patterns).findings:
        lines = sorted({text.count("\n", 0, each.start) + 1 for each in found})
        raise InvalidFileError(
            path, f"has a secret (line {', '.join(map(str, lines))})",
            "take it out and revoke it: the key goes in the environment variable that api_key_env names",
        )
    return load_yaml_model(path, LLMSettings)
