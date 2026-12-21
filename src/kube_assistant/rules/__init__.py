"""The rules layer: what the code guarantees, whatever the LLM writes (docs/04-rules-spec.md).

This is its public API, and the only thing the orchestrator imports. In a turn:

* step 1: ``preprocess`` (confirmation, secrets, pasted content);
* step 5: ``version_facts``, and ``describe``, the only wording of a fact;
* step 8: ``guard``, whose pending action takes the session's slot through ``offer``.

``load_rules`` and ``load_secret_patterns`` read their configuration once, at startup. The other modules
are internal. ``preprocess`` and ``version_facts`` are also the names of modules: from this package,
the names are the functions.
"""

from kube_assistant.rules.confirmation import offer
from kube_assistant.rules.guard_edits import GuardFailure
from kube_assistant.rules.output_guard import guard
from kube_assistant.rules.preprocess import preprocess
from kube_assistant.rules.rule_set import RuleSet, load_rules
from kube_assistant.rules.secrets import SecretPatterns, load_secret_patterns
from kube_assistant.rules.version_facts import describe, version_facts
from kube_assistant.schemas.guard import GuardResult
from kube_assistant.schemas.preprocess import Preprocessed, PreprocessTrace

__all__ = [
    "GuardFailure",
    "GuardResult",
    "PreprocessTrace",
    "Preprocessed",
    "RuleSet",
    "SecretPatterns",
    "describe",
    "guard",
    "load_rules",
    "load_secret_patterns",
    "offer",
    "preprocess",
    "version_facts",
]
