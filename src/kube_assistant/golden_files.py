"""Files in git with what the code writes for fixed inputs: the prompts (D83) and the replies as they are drawn (D96). A
change shows in the diff of a pull request, and only ``--update`` writes them."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path


def differences(folder: Path, expected: Mapping[str, bytes]) -> list[str]:
    """The names that are missing, that changed, or that no case writes."""
    kept = {path.name: path.read_bytes() for path in folder.glob("*")}
    return sorted(name for name in expected.keys() | kept.keys() if expected.get(name) != kept.get(name))


def write(folder: Path, expected: Mapping[str, bytes]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in expected.items():
        (folder / name).write_bytes(content)
    for path in folder.glob("*"):
        if path.name not in expected:
            path.unlink()                       # of a case that is gone


def command(arguments: Sequence[str] | None, *, module: str, about: str, problems: Callable[[], list[str]],
            update: Callable[[], None]) -> int:
    parser = argparse.ArgumentParser(prog=f"python -m {module}", description=about)
    parser.add_argument("--update", action="store_true", help="write the files, and read their diff before a commit")
    different = problems()
    if parser.parse_args(arguments).update:
        update()
        print(f"updated: {', '.join(different) or 'nothing'}")
        return 0
    print(f"different: {', '.join(different)}" if different else "ok")
    return 1 if different else 0
