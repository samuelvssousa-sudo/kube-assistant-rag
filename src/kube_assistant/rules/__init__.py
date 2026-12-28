"""The rules layer: what the code guarantees, whatever the LLM writes (docs/04-rules-spec.md).

This is its public API, and the only thing the orchestrator imports. In a turn:

* step 1: ``preprocess`` (confirmation, session commands, secrets, pasted content);
* step 5: ``version_facts``, and ``describe``, the only wording of a fact;
* step 8: ``guard``, whose pending action takes the session's slot through ``offer``;
* step 9, for memory/: ``find_pasted`` and ``minor_version``, the same readings of a message and of a
  version; ``incident_problem``, the guard's reading of an incident; and ``profile_saved``,
  ``profile_ask`` and ``incident_confirmation``, the notices of the memory; ``redact``, for the summary;
  ``command_reply``, what a session command answers; and ``NOTHING_TO_CONFIRM``, what a confirmation that
  lost a race answers.

``load_rules`` and ``load_secret_patterns`` read their configuration once, at startup. The other modules
are internal. ``preprocess`` and ``version_facts`` are also the names of modules: from this package,
the names are the functions.
"""

from kube_assistant.rules.command_replies import command_reply
from kube_assistant.rules.confirmation import offer
from kube_assistant.rules.guard_edits import GuardFailure
from kube_assistant.rules.guard_notices import NOTHING_TO_CONFIRM, incident_confirmation, profile_ask, profile_saved
from kube_assistant.rules.incident_text import incident_problem
from kube_assistant.rules.output_guard import guard
from kube_assistant.rules.pasted import find_pasted
from kube_assistant.rules.preprocess import preprocess
from kube_assistant.rules.rule_set import RuleSet, load_rules
from kube_assistant.rules.secrets import SecretPatterns, load_secret_patterns, redact
from kube_assistant.rules.version_facts import describe, minor_version, version_facts
from kube_assistant.schemas.guard import GuardResult
from kube_assistant.schemas.preprocess import Preprocessed, PreprocessTrace

__all__ = [
    "GuardFailure",
    "GuardResult",
    "NOTHING_TO_CONFIRM",
    "PreprocessTrace",
    "Preprocessed",
    "RuleSet",
    "SecretPatterns",
    "command_reply",
    "describe",
    "find_pasted",
    "guard",
    "incident_confirmation",
    "incident_problem",
    "load_rules",
    "load_secret_patterns",
    "minor_version",
    "offer",
    "preprocess",
    "profile_ask",
    "profile_saved",
    "redact",
    "version_facts",
]
