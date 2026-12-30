"""``config/context.yaml``: how much a turn may send to the model, and how it is estimated (D82)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from kube_assistant.prompts import Prompt
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError, load_yaml_model


class ContextSettings(StrictModel):
    version: Literal[1]
    window_tokens: int = Field(ge=1)            # of the model: the input and the output
    max_input_tokens: int = Field(ge=1)
    bytes_per_token: int = Field(ge=1, le=4)

    def tokens(self, *texts: str) -> int:
        """An estimate that needs no tokenizer. Bytes, and not characters, as the budget of a run (D79)."""
        return math.ceil(sum(len(text.encode("utf-8")) for text in texts) / self.bytes_per_token)


def fixed_texts(prompt: Prompt) -> tuple[str, str]:
    """What every turn sends: the prompt, and the schema of what the model must return."""
    if not issubclass(prompt.schema, BaseModel):
        raise ValueError(f"the prompt {prompt.name!r} returns plain text: only one with a schema can answer a turn")
    return prompt.text, json.dumps(prompt.schema.model_json_schema())


def load_context_settings(path: Path, prompt: Prompt, llm: LLMSettings) -> ContextSettings:
    """Raises InvalidFileError, also when no turn could ever fit: at startup, and not in the first turn."""
    settings = load_yaml_model(path, ContextSettings)
    whole = settings.max_input_tokens + llm.max_output_tokens
    if whole > settings.window_tokens:
        raise InvalidFileError(path, f"max_input_tokens and the max_output_tokens of the LLM are {whole}, "
                                     f"more than window_tokens, {settings.window_tokens}")
    if (fixed := settings.tokens(*fixed_texts(prompt))) >= settings.max_input_tokens:
        raise InvalidFileError(path, f"the prompt {prompt.name!r} and its schema need about {fixed} tokens, and "
                                     f"max_input_tokens is {settings.max_input_tokens}: no message would fit")
    return settings
