"""R4 on what a model wrote. Its text is JSON, where a line break is two characters, so ``password: x`` at the
beginning of a line isn't one for the patterns. So it is read twice: as it is, and with its escapes undone."""

from __future__ import annotations

import json
import re

from kube_assistant.rules import SecretPatterns, redact

MAX_EXCERPT = 2000
# Not the halves of a surrogate pair: alone, they are no text.
_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u(?![dD][89a-fA-F])[0-9a-fA-F]{4})')


def unescaped(text: str) -> str:
    return _ESCAPE.sub(lambda found: json.loads(f'"{found[0]}"'), text)


def excerpt(text: str, patterns: SecretPatterns) -> str:
    """For the trace: redacted first and cut after, or the cut could leave a piece that R4 doesn't recognize."""
    clean = redact(text, patterns).text
    again = redact(unescaped(clean), patterns)
    return (again.text if again.findings else clean)[:MAX_EXCERPT]


def secret_kinds(text: str, patterns: SecretPatterns) -> set[str]:
    return {finding.kind for reading in (text, unescaped(text)) for finding in redact(reading, patterns).findings}
