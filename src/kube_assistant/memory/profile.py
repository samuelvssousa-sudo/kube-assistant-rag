"""From the decisions of a turn to its profile writes and notices (architecture §4, D47, D48). Pure.

* **The same value as stored: nothing**, no write and no notice. The LLM may propose a fact in every
  turn, and repeating it changes nothing.
* **A new value: written, and announced**, with the value it replaced. The notice is part of the answer,
  so the stored reply says what was saved.
* **Two accepted values of one key in one turn: neither**, and the user is asked.
* **A rejection asks the user only when the current message caused it**: an ambiguous statement, or a
  value seen only in what was pasted, in this message, unless it is the stored value already. A made-up value (`not_stated`), another value
  (`contradicted`) or an invalid one changes nothing the user sees: the trace keeps the reason.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import get_args

from kube_assistant.rules import profile_ask, profile_saved
from kube_assistant.schemas.guard import GuardedAnswer, Notice
from kube_assistant.schemas.llm_output import ProfileKey
from kube_assistant.schemas.profile import Accepted, ProfileDecision, ProfileFact, Rejection
from kube_assistant.strict_model import StrictModel

__all__ = ["ProfileUpdate", "profile_updates"]


class ProfileUpdate(StrictModel):
    writes: tuple[Accepted, ...]            # for `TurnWrite.profile`
    notices: tuple[Notice, ...]

    def shown_in(self, answer: GuardedAnswer) -> GuardedAnswer:
        """The answer with these notices after its own, before the turn is written."""
        return answer.with_notices(self.notices)


def profile_updates(
    decisions: Sequence[ProfileDecision], profile: Iterable[ProfileFact], current_message_id: str
) -> ProfileUpdate:
    """``profile``: the user's facts as step 2 read them."""
    stored = {fact.key: fact.value for fact in profile}
    writes: list[Accepted] = []
    notices: list[Notice] = []
    for key in get_args(ProfileKey):
        of_key = [decision for decision in decisions if decision.key == key]
        accepted = {decision.value: decision for decision in of_key if isinstance(decision, Accepted)}
        if len(accepted) == 1:
            (fact,) = accepted.values()
            if fact.value != stored.get(key):
                writes.append(fact)
                notices.append(profile_saved(key, fact.value, stored.get(key)))
        elif accepted or any(
            decision.value != stored.get(key) for decision in _here(of_key, Rejection.AMBIGUOUS, current_message_id)
        ):
            notices.append(profile_ask(key, None))
        elif pasted := [
            decision.value for decision in _here(of_key, Rejection.PASTED_WITHOUT_PATTERN, current_message_id)
            if decision.value != stored.get(key)
        ]:
            notices.append(profile_ask(key, pasted[0]))
    return ProfileUpdate(writes=tuple(writes), notices=tuple(notices))


def _here(decisions: Sequence[ProfileDecision], reason: Rejection, message_id: str) -> list[ProfileDecision]:
    return [
        decision for decision in decisions
        if not isinstance(decision, Accepted) and decision.reason is reason and decision.message_id == message_id
    ]
