"""What the code of a module imports, and what in it looks like a rule: for the packages that may have none
(``orchestrator/``, D84, and ``app/``, D99)."""

from __future__ import annotations

import ast
import re


def imports(source: str) -> list[tuple[str, tuple[str, ...]]]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            found.append((node.module or "", tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found += [(alias.name, ()) for alias in node.names]
    return found


def policies(source: str) -> list[str]:
    """What looks like a rule: a regex, a number, a list of words, a risk level."""
    found = [f"imports {name}" for name, names in imports(source) if name in ("re", "regex") or "RiskLevel" in names]
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value not in (0, 1):
            found.append(f"the number {node.value}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"L[0-3]", node.value):
            found.append(f"the level {node.value}")
        if isinstance(node, (ast.List, ast.Set, ast.Tuple)) and len(node.elts) > 1 and all(
            isinstance(each, ast.Constant) and isinstance(each.value, str) for each in node.elts
        ):
            found.append(f"the words {[each.value for each in node.elts]}")
    return found
