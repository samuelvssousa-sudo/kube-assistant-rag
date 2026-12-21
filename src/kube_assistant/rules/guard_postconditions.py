"""The output guard checks its own answer before it returns it (docs/02-architecture.md §3.2).

The golden set proves the cases it has; this proves the next one. The guarded answer is read again
with the same detectors, and the turn is aborted (``GuardFailure``) if any of these still holds:

* an L2 or L3 command in the answer, in a shown command or in the purpose of a shown or held one;
* (enforced) a public link outside a command, or a command whose address no source has;
* (enforced) a `[n]` without its citation, or an `[inc_…]` that step 2 didn't load.
"""

from __future__ import annotations

from collections.abc import Mapping

from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.guard_commands import Judge, prompted, text_commands, without_prompt
from kube_assistant.rules.guard_edits import CITATION_MARKER, INCIDENT_MARKER, GuardFailure
from kube_assistant.rules.guard_links import find_links
from kube_assistant.schemas.guard import GuardContext, GuardedAnswer
from kube_assistant.schemas.risk import RiskLevel


def verify(answer: GuardedAnswer, context: GuardContext, judge: Judge, modes: Mapping[str, tuple[bool, ...]]) -> None:
    """Read the guarded answer again with the same detectors, and fail closed if a guarantee broke.

    ``modes``: for each guarded text, the prompt mode of the blocks the model wrote (edits never add or
    remove a block). A text the guard didn't change is read as it is."""
    for shown in answer.commands:
        if judge(without_prompt(shown.command)).level > RiskLevel.L1:
            raise GuardFailure(f"a shown command is above L1: {shown.command!r}")
    held = answer.pending_action.commands if answer.pending_action else ()
    texts = [answer.answer, *(shown.purpose for shown in answer.commands), *(command.purpose for command in held)]
    enforced = context.grounding == "enforced"
    markers = {citation.marker for citation in answer.citations}
    for text in texts:
        reading = read_answer(text)
        written_modes = modes[text] if text in modes else prompted(reading)
        if len(written_modes) != len(reading.blocks):
            raise GuardFailure("the guard added or removed a code block")
        commands = text_commands(reading, judge.rules, written_modes)
        for found in commands:
            judgement = judge(found.command)
            if judgement.level > RiskLevel.L1:
                raise GuardFailure(f"an {judgement.level} command is still visible: {found.detail!r}")
            if enforced and judgement.unsourced:
                raise GuardFailure(f"a command with an address no source has is still visible: {found.detail!r}")
        if not enforced:
            continue
        own = [span for found in commands for span in found.spans]
        links = [*find_links(reading.text, bare=False), *find_links(reading.prose)]
        if any(not any(begin <= link.start < end for begin, end in own) for link in links):
            raise GuardFailure("a link written by the model is still visible")
        if any(int(match[1]) not in markers for match in CITATION_MARKER.finditer(reading.prose)):
            raise GuardFailure("a citation marker has no citation")
        if any(match[1] not in context.incident_ids for match in INCIDENT_MARKER.finditer(reading.prose)):
            raise GuardFailure("an incident that was not loaded is still cited")
