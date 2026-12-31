"""The transport of the provider that ``config/llm.yaml`` names, with its key (docs/02-architecture.md D90, D93).

The only code that reads the key: once, at startup. It goes from here to the SDK, and to no setting, no environment and no
message. The SDK is imported here, inside the function, because it takes a second, and who replays a recording needs none.
"""

from __future__ import annotations

import os
from pathlib import Path

from kube_assistant.llm.ledger import LEDGER, Ledger, read_ledger
from kube_assistant.llm.transport import Transport
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.startup_error import StartupError
from kube_assistant.yaml_files import InvalidFileError

KEYS = Path("chaves.env")                       # not in git


def make_transport(root: Path, settings: LLMSettings) -> Transport:
    """``root``: the folder with ``data/`` and ``chaves.env``. Raises StartupError, and calls nobody."""
    if settings.provider != "openai":
        raise StartupError(f"config/llm.yaml: the provider {settings.provider!r} has no transport: it is for the tests")
    key = _key(root / KEYS, settings.api_key_env)
    try:
        read_ledger(root / LEDGER)
    except InvalidFileError as error:
        problem = error.message(relative_to=root)
    else:
        from kube_assistant.llm.openai_transport import OpenAITransport
        return OpenAITransport(settings, key, Ledger(root / LEDGER, settings.spend_limit_usd))
    raise StartupError(problem)


def _key(path: Path, name: str) -> str:
    key = os.environ.get(name, "").strip() or _in_file(path, name)
    if not key:
        raise StartupError(f"the key of the LLM is missing: set the environment variable {name}, or write {name}=... in {path.name}")
    if not key.isascii() or not key.isprintable() or " " in key:
        raise StartupError(f"the key of the LLM in {name} is not a key: it has a character that no key has")
    return key


def _in_file(path: Path, name: str) -> str:
    """Lines of ``NAME=value``. The value isn't put in the environment, which other processes inherit."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as error:
        problem = f"{path.name}: cannot be read ({type(error).__name__})"
    else:
        found = [value.strip().strip("'\"") for left, equals, value in (line.partition("=") for line in lines)
                 if equals and left.strip() == name]
        return found[-1] if found else ""
    raise StartupError(problem)
