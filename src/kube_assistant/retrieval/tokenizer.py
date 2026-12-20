"""Words of a text for BM25 (decision D14). Chunks and questions go through the same function.

Kubernetes text is full of compounds: `--grace-period`, `targetPort`, `CrashLoopBackOff`,
`spec.containers`. ``keep`` (the configured choice) leaves them whole: a rare exact word is what BM25
is here for, and parts like "pod" or "back" add noise. A user who writes "crash loop" in plain words
is found by the embeddings.
"""

from __future__ import annotations

import re

from kube_assistant.retrieval.settings import TokenizerSettings

_COMPOUND = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")
_ALPHANUMERIC = re.compile(r"[A-Za-z0-9]+")
# Parts of a camelCase word: an acronym (OOM|Killed), a capitalized or lowercase word, digits.
_CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

# Function words only. `not`, `no`, `up`, `down`, `off`, `before` and `after` carry meaning here.
STOPWORDS = frozenset(
    "a an and any are as at be been but by can could did do does for from had has have how i if in into "
    "is it its me my of on or our should so some than that the their them then there these they this to "
    "was we were what when where which who why will with would you your".split()
)


def tokenize(text: str, settings: TokenizerSettings) -> list[str]:
    """Lowercase tokens in reading order; repeated words stay repeated (BM25 counts them)."""
    tokens: list[str] = []
    for match in _COMPOUND.finditer(text):
        compound = match.group()
        words = _ALPHANUMERIC.findall(compound)
        if settings.compounds == "split":
            tokens += words
        elif settings.compounds == "keep":
            tokens.append(compound)
        else:
            tokens += _with_parts(compound, words)
    lowered = [token.lower() for token in tokens]
    return [token for token in lowered if token not in STOPWORDS] if settings.stopwords else lowered


def _with_parts(compound: str, words: list[str]) -> list[str]:
    """`grace-period` → itself, grace, period; `targetPort` → itself, target, Port."""
    tokens = [compound]
    for word in words:
        if word != compound:
            tokens.append(word)
        parts = _CAMEL_PART.findall(word)
        if len(parts) > 1:
            tokens += parts
    return tokens
