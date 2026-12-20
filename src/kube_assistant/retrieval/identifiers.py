"""Names as Kubernetes writes them: `targetPort`, `OOMKilled`, `ImagePullBackOff`.

A question that has one of these names, and the base too, is about something the base mentions: the
strong lexical evidence of the coverage signal (D16).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_WORD = re.compile(r"[A-Za-z0-9]+")
# Two words joined: a lowercase letter then a capital (targetPort), or an acronym then a word
# (OOMKilled, but not the plural "URLs").
_JOINED = re.compile(r"[a-z][A-Z]|[A-Z]{2}[a-z]{2}")
# Shorter ones are units (MiB) and pieces of encoded data. Quantities (128MiB) start with a digit.
_MIN_LENGTH = 5


def identifiers(text: str) -> set[str]:
    return {
        word for word in _WORD.findall(text)
        if len(word) >= _MIN_LENGTH and word[0].isalpha() and _JOINED.search(word)
    }


class IdentifierIndex:
    """The identifiers of the whole base. Users don't always type the capitals, so case is ignored."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._names = {name.lower(): name for text in texts for name in sorted(identifiers(text))}

    def found_in(self, question: str) -> tuple[str, ...]:
        """The identifiers of the base that the question names, spelled as in the base."""
        words = {word.lower() for word in _WORD.findall(question)}
        return tuple(sorted(self._names[word] for word in words if word in self._names))
