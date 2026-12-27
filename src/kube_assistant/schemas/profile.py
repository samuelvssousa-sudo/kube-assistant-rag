"""The profile's provenance check (memory/provenance.py; docs/02-architecture.md §4, D45-D48).

The LLM proposes a ``ProfileCandidate``; the code answers with a ``ProfileDecision``: ``Accepted``, which
is what gets written, or ``Rejected``, with its reason, for the trace. A ``ProfileFact`` is what the
profile holds, read back for the context.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Literal, get_args

from pydantic import AwareDatetime, Field, model_validator

from kube_assistant.schemas.chunk import VERSION_PATTERN
from kube_assistant.schemas.llm_output import ProfileKey
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.strict_model import StrictModel

Provider = Literal["aws", "gcp", "azure"]
EXCERPT_LENGTH = 120                        # the most a stored excerpt has (§4); config/memory.yaml may say less
_ONE_LINE = r"^[^\r\n]*$"


def check_value(key: ProfileKey, value: str) -> None:
    """The form a stored value has: a minor version, or a provider of the closed list."""
    if key == "cluster_version" and not re.match(VERSION_PATTERN, value):
        raise ValueError(f"a cluster version is stored as its minor, like 1.31, not {value!r}")
    if key == "cloud_provider" and value not in get_args(Provider):
        raise ValueError(f"a cloud provider is one of {get_args(Provider)}, not {value!r}")


class UserMessage(StrictModel):
    """A message of the user, redacted: the only kind of source of a fact (§4). Never a reply, never the
    summary: no type of theirs can be made into one."""

    message_id: str = Field(min_length=1)
    text: str                               # redacted by step 1

    @classmethod
    def of(cls, message_id: str, message: Preprocessed) -> UserMessage:
        """The message of the current turn, which is not stored yet."""
        return cls(message_id=message_id, text=message.text)


class Rejection(StrEnum):
    """Why a candidate was not written. A closed list, so the evals count each one."""

    NOT_STATED = "not_stated"                           # nowhere in the user's messages: made up
    PASTED_WITHOUT_PATTERN = "pasted_without_pattern"   # only in pasted text, outside the key's patterns
    AMBIGUOUS = "ambiguous"                             # stated with another value after a negation, or in a question (D45)
    CONTRADICTED = "contradicted"                       # the newest statement names another value (D47)
    INVALID_VALUE = "invalid_value"                     # not a version, or not a provider of the list


class Accepted(StrictModel):
    """A fact the user stated: what is written to the profile, in the turn's transaction."""

    decision: Literal["accepted"] = "accepted"
    key: ProfileKey
    value: str
    source_message_id: str = Field(min_length=1)        # where it was found: not always the current message
    excerpt: str = Field(min_length=1, max_length=EXCERPT_LENGTH, pattern=_ONE_LINE)

    @model_validator(mode="after")
    def _normalized(self) -> Accepted:
        check_value(self.key, self.value)
        return self


class Rejected(StrictModel):
    decision: Literal["rejected"] = "rejected"
    key: ProfileKey
    value: str                              # normalized when it could be; else as the LLM wrote it
    reason: Rejection
    # The message where the reason was found: the one that decided (ambiguous, contradicted), or the newest
    # paste with the value. None: there is no such message (not stated, invalid value).
    message_id: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Rejected:
        if (self.message_id is None) != (self.reason in (Rejection.NOT_STATED, Rejection.INVALID_VALUE)):
            raise ValueError(f"a rejection for {self.reason} names its message exactly when there is one")
        return self


ProfileDecision = Annotated[Accepted | Rejected, Field(discriminator="decision")]


class ProfileFact(StrictModel):
    """One key of a user's profile, as stored (§4). The excerpt keeps the reason after the message goes."""

    key: ProfileKey
    value: str
    source_message_id: str                  # may point to a deleted message
    source_excerpt: str = Field(max_length=EXCERPT_LENGTH, pattern=_ONE_LINE)
    created_at: AwareDatetime
