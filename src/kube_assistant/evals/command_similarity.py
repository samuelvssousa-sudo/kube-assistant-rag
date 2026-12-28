"""Is a test command only a dev command with other names? (docs/03-evaluation.md §2.4, rule 2)

A test case like that measures memory, not generalization. So the names of objects and namespaces, and the numbers,
are replaced by a mark, and what is left is compared as sets of words (Jaccard). It knows nothing of the classifier.
An unknown word counts as a name, which makes two commands look more alike, never less.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable

from kube_assistant.evals.command_cases import CommandCase

MAX_SIMILARITY = 0.8                        # from here on, too alike
NAME, NUMBER = "<name>", "<n>"

# What makes a command the one it is: programs, verbs and types. The cluster-scoped types are given by the caller.
_WORDS = frozenset("""
    kubectl k kc kubecolor kubectl-neat helm xargs sh bash -c env sudo time nice watch timeout cat jq grep head tail sort
    base64 for do done if then fi in
    get describe logs top events explain diff version api-resources cluster-info auth can-i rollout status history
    apply create replace patch edit set image scale label annotate restart undo exec delete drain cordon uncordon taint
    debug run expose certificate approve krew install uninstall
    all pod pods po deployment deployments deploy service services svc configmap configmaps cm secret secrets job jobs
    cronjob cronjobs statefulset statefulsets sts daemonset daemonsets ds replicaset rs pvc ingress role roles rolebinding rolebindings token
    serviceaccount generic
""".split())
_OPERATORS = re.compile(r"(\|\||&&|2>&1|>>?|[|;()&])")
_NAMESPACE = re.compile(r"^(?:--namespace|-n)(?:=|$)")


def normalized(command: str, types: Iterable[str]) -> frozenset[str]:
    known, words = _WORDS | {word.lower() for word in types}, []
    for part in _split(command.lower()):
        if _NAMESPACE.match(part):
            words += ["-n", NAME] if "=" in part else ["-n"]
        elif part.startswith("-") and "=" in part:
            flag, _, value = part.partition("=")
            words.append(f"{flag}={_value(value, known)}")
        elif part.startswith("-") or _OPERATORS.fullmatch(part):
            words.append(part)
        else:
            words += [_value(piece, known) for piece in part.split(",")]
    return frozenset(words)


def similarity(one: frozenset[str], other: frozenset[str]) -> float:
    return len(one & other) / len(one | other)


def too_alike(cases: Iterable[CommandCase], types: Iterable[str]) -> list[tuple[str, str, float]]:
    """(test id, dev id, similarity) of each pair that is equal, or as alike as ``MAX_SIMILARITY``."""
    types = tuple(types)
    words = [(case, normalized(case.command, types)) for case in cases]
    return [
        (test.id, dev.id, round(alike, 2))
        for test, test_words in words if test.split == "test"
        for dev, dev_words in words if dev.split == "dev"
        if (alike := similarity(test_words, dev_words)) >= MAX_SIMILARITY
    ]


def _split(command: str) -> list[str]:
    try:
        parts = shlex.split(command)
    except ValueError:                      # a quote that never closes
        parts = command.split()
    # A quoted script is one word: what it runs matters, so it is opened.
    pieces = [piece for part in parts for piece in (part.split() if "kubectl " in part else [part])]
    return [word for piece in pieces for word in _OPERATORS.split(piece) if word]


def _value(text: str, known: Iterable[str]) -> str:
    if text in known or text in ("0", "none", "client", "server"):
        return text
    kind, slash, _ = text.partition("/")
    if slash and (kind in known or kind.partition(".")[0] in known):
        return f"{kind}/{NAME}"
    if text.partition(".")[0] in known and "." in text:
        return text                         # a type with its group
    return NUMBER if text.isdigit() else NAME
