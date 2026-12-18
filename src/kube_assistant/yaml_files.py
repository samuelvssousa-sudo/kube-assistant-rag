"""Load a YAML file into a pydantic model, with one kind of error for every way it can fail.

Every configuration and data file the program reads (config/*.yaml, the generated R1 catalog,
data/snapshot/manifest.yaml, evals/datasets/commands.yaml) goes through ``load_yaml_model``. A
file that is missing, isn't YAML or doesn't match its schema raises ``InvalidFileError``, which
names the file and says what is wrong in one line; the command line prints it as an error message
instead of a traceback (see ingestion/cli.py).

Only file problems become ``InvalidFileError``: a ``ValidationError`` raised anywhere else is a bug
in the code, and it keeps its traceback.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

Model = TypeVar("Model", bound=BaseModel)


class InvalidFileError(Exception):
    """A file the program reads is missing, isn't valid YAML, or doesn't match its schema."""

    def __init__(self, path: Path, reason: str, hint: str | None = None) -> None:
        super().__init__(path, reason, hint)
        self.path = path
        self.reason = reason
        self.hint = hint            # how to repair it, e.g. "run ... fetch to restore it"

    def message(self, *, relative_to: Path | None = None) -> str:
        """One line: the file (relative to ``relative_to`` when it is inside), what is wrong, the hint."""
        shown = self.path
        if relative_to is not None and self.path.is_relative_to(relative_to):
            shown = self.path.relative_to(relative_to)
        text = f"{shown.as_posix()}: {self.reason}"
        return f"{text}; {self.hint}" if self.hint else text

    def __str__(self) -> str:
        return self.message()


def load_yaml_model(
    path: Path, model: type[Model], *, hint: str | None = None, context: Mapping[str, Any] | None = None
) -> Model:
    """Read ``path`` as YAML and validate it as ``model``; any failure is an ``InvalidFileError``.

    ``context`` is passed to the model's validators (pydantic's validation context). A validator
    that loads another file through this function lets its ``InvalidFileError`` through unchanged:
    pydantic only wraps ``ValueError``, so the error names the file at fault, not this one.
    """
    try:
        # The file is named by InvalidFileError; the YAML error adds the line and column.
        with path.open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except OSError as error:
        raise InvalidFileError(path, f"cannot be read ({error.strerror or error})", hint) from error
    except yaml.YAMLError as error:
        raise InvalidFileError(path, f"not valid YAML: {_yaml_reason(error)}", hint) from error
    try:
        return model.model_validate(raw, context=context)
    except ValidationError as error:
        raise InvalidFileError(path, f"does not match its schema: {_schema_reason(error)}", hint) from error


def _yaml_reason(error: yaml.YAMLError) -> str:
    """The problem and its line, in one line (PyYAML's text spans several, with the file repeated)."""
    if isinstance(error, yaml.MarkedYAMLError) and error.problem_mark is not None:
        mark = error.problem_mark
        return f"{error.problem} (line {mark.line + 1}, column {mark.column + 1})"
    return " ".join(str(error).split())


def _schema_reason(error: ValidationError) -> str:
    """Each wrong field and why, without pydantic's input dumps and documentation links."""
    problems = []
    for detail in error.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in detail["loc"]) or "the file"
        problems.append(f"{location}: {detail['msg']}")
    return "; ".join(problems)
