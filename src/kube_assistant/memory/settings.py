"""The typed view of ``config/memory.yaml``: the limits of a session's context, and how the provenance check
recognizes each key (§4, D46).

Every regex is compiled at load time, and every way the file can be wrong is refused then, naming the
entry: a check that runs on every turn never meets a bad configuration.
"""

from __future__ import annotations

import re
from functools import cached_property
from pathlib import Path
from typing import Literal, get_args

from pydantic import Field, ValidationError, model_validator

from kube_assistant.schemas.llm_output import ProfileKey
from kube_assistant.schemas.memory import SUMMARY_LENGTH
from kube_assistant.schemas.profile import EXCERPT_LENGTH, Provider
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

_WORD_EDGE_BEFORE = r"(?<![\w.@/-])"
_WORD_EDGE_AFTER = r"(?![\w-]|\.\w)"


class KeyPattern(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9-]+$")
    regex: str

    @model_validator(mode="wrap")
    @classmethod
    def _named(cls, data: object, handler):  # noqa: ANN206
        """An error names the pattern, not only its position in the list."""
        try:
            return handler(data)
        except ValidationError as error:
            name = data.get("name") if isinstance(data, dict) else None
            reasons = "; ".join(
                f"{'.'.join(map(str, detail['loc']))}: {detail['msg']}"
                for detail in error.errors(include_url=False, include_input=False)
            )
            raise ValueError(f"pattern {name!r}: {reasons}") from None

    @cached_property
    def compiled(self) -> re.Pattern[str]:
        try:
            compiled = re.compile(self.regex)
        except re.error as error:
            raise ValueError(f"pattern {self.name!r}: invalid regular expression: {error}") from None
        if "value" not in compiled.groupindex:
            raise ValueError(f"pattern {self.name!r}: the regex has no group named value")
        return compiled


class ProfileSettings(StrictModel):
    excerpt_length: int = Field(ge=40, le=EXCERPT_LENGTH)
    patterns: dict[ProfileKey, tuple[KeyPattern, ...]]
    providers: dict[Provider, tuple[str, ...]]

    @model_validator(mode="after")
    def _complete(self) -> ProfileSettings:
        for what, found, known in (("key", self.patterns, ProfileKey), ("provider", self.providers, Provider)):
            if missing := sorted(set(get_args(known)) - set(found)):
                raise ValueError(f"no entry for the {what}s {missing}")
        names = [pattern.name for patterns in self.patterns.values() for pattern in patterns]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"duplicate pattern names: {duplicates}")
        words: dict[str, Provider] = {}
        for provider, synonyms in self.providers.items():
            if provider not in synonyms:
                raise ValueError(f"provider {provider!r}: its own name is not among its words")
            for word in synonyms:
                if word != " ".join(word.lower().split()) or not word:
                    raise ValueError(f"provider {provider!r}: {word!r} is not lowercase words with single blanks")
                if words.setdefault(word, provider) != provider:
                    raise ValueError(f"{word!r} is a word of {words[word]!r} and of {provider!r}")
        _ = [pattern.compiled for patterns in self.patterns.values() for pattern in patterns], self.provider_words
        return self

    @cached_property
    def provider_of(self) -> dict[str, Provider]:
        """Each word, lowercase, and its provider."""
        return {word: provider for provider, synonyms in self.providers.items() for word in synonyms}

    @cached_property
    def provider_words(self) -> re.Pattern[str]:
        """Any provider word, whole, case and blanks ignored: the longest first, so `google cloud
        platform` wins over `google cloud`."""
        words = sorted(self.provider_of, key=len, reverse=True)
        alternatives = "|".join(r"\s+".join(map(re.escape, word.split())) for word in words)
        return re.compile(f"{_WORD_EDGE_BEFORE}(?:{alternatives}){_WORD_EDGE_AFTER}", re.IGNORECASE)

    def provider(self, text: str) -> Provider | None:
        return self.provider_of.get(" ".join(text.lower().split()))


class SessionSettings(StrictModel):
    """The short-term memory: what of a session goes into the context (D60, D61)."""

    window_turns: int = Field(ge=1, le=20)
    summary_turns: int = Field(ge=2, le=20)             # in one call. With 1, a missed turn would never be caught up
    summary_length: int = Field(ge=200, le=SUMMARY_LENGTH)


class MemorySettings(StrictModel):
    version: Literal[1]
    session: SessionSettings
    profile: ProfileSettings


def load_memory_settings(path: Path) -> MemorySettings:
    """Read and check ``config/memory.yaml``. Raises InvalidFileError, one line, naming the entry at fault."""
    return load_yaml_model(path, MemorySettings)
