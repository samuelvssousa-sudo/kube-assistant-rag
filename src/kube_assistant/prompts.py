"""Loads the prompts of ``prompts/``, each with the hash that the trace records (D69).

A prompt is one Markdown file: a header between two ``---`` lines (``name``, ``purpose``, ``schema``, ``status``), and
the text that the model reads. The hash is of the whole file, header included, with LF line endings, so a checkout
on Windows gives the same one.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kube_assistant.schemas.llm import Purpose
from kube_assistant.schemas.llm_output import LLMOutput, SummaryOutput
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
# What the model must return: a class of schemas/.
SCHEMAS: dict[str, type[BaseModel]] = {"LLMOutput": LLMOutput, "SummaryOutput": SummaryOutput}
_NAME = re.compile(r"[a-z][a-z0-9_-]*")
_FILE = re.compile(r"---\n(?P<header>.*?)\n---\n(?P<text>.*)", re.DOTALL)

Status = Literal["draft", "ready"]


@dataclass(frozen=True)
class Prompt:
    name: str
    purpose: Purpose
    schema: type[BaseModel]
    status: Status
    text: str
    sha256: str


class _Header(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    purpose: Purpose
    output: str = Field(alias="schema")     # `schema` is a method of pydantic's models
    status: Status


def load_prompt(name: str, *, folder: Path = PROMPTS, allow_draft: bool = False) -> Prompt:
    """Raises InvalidFileError. ``allow_draft`` is for tests: a draft must never reach an evaluation, so it is an argument
    that a reader of the code sees, and not a setting or an environment variable."""
    path = folder / f"{name}.md"
    if not _NAME.fullmatch(name) or not path.is_file():         # the pattern first: a name is never a path
        known = sorted(each.stem for each in folder.glob("*.md") if _NAME.fullmatch(each.stem))
        raise InvalidFileError(folder, f"has no prompt {name!r}", f"it has {', '.join(known) or 'none'}")
    try:
        content = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidFileError(path, f"cannot be read ({type(error).__name__})") from error
    header, text = _read(path, content)
    if header.name != name:
        raise InvalidFileError(path, f"its header is of the prompt {header.name!r}")
    if header.output not in SCHEMAS:
        raise InvalidFileError(path, f"unknown schema {header.output!r}: it must be one of {', '.join(SCHEMAS)}")
    if header.status == "draft" and not allow_draft:
        raise InvalidFileError(path, "is a draft, and only a test may use one")
    return Prompt(name=name, purpose=header.purpose, schema=SCHEMAS[header.output], status=header.status, text=text,
                  sha256=hashlib.sha256(content.encode("utf-8")).hexdigest())


def _read(path: Path, content: str) -> tuple[_Header, str]:
    parts = _FILE.fullmatch(content)
    if parts is None:
        raise InvalidFileError(path, "must begin with a header between two `---` lines")
    try:
        header = _Header.model_validate(yaml.safe_load(parts["header"]))
    except yaml.YAMLError as error:
        raise InvalidFileError(path, "its header is not valid YAML") from error
    except ValidationError as error:
        wrong = "; ".join(f"{'.'.join(map(str, each['loc'])) or 'header'}: {each['msg']}" for each in error.errors())
        raise InvalidFileError(path, f"its header is wrong: {wrong}") from error
    text = parts["text"].strip()
    if not text:
        raise InvalidFileError(path, "has no text after its header")
    return header, text
