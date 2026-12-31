"""The output guard (step 8, docs/02-architecture.md §3.2): an ``LLMOutput`` becomes the only answer the
user may see, plus one ``GuardEvent`` for each thing removed, held or, in configuration A, recorded.

First, R4 takes the secrets out of all that the model wrote (D94, ``guard_secrets``). Then three layers, so the checks never step on each other (D28):

1. **one reading** of each text (``answer_text.read_answer``): code blocks, inline code, sentences;
2. **checks that only propose edits** on that reading: commands (R1, ``guard_commands``), links
   (``guard_links``), citation markers, version claims (R2, ``guard_versions``) and incidents;
3. **one application** per text: an edit inside another leaves the text to it and keeps its event,
   then the notices are added (``guard_notices``).

Commands are enforced in both configurations; citations, links, versions and incidents are only
recorded (`logged`) in configuration A. Nothing is caught here: an exception aborts the turn
(§3.7). Before returning, the guard reads its own answer again and raises if a guarantee doesn't
hold (``GuardFailure``): the golden set proves the cases it has, this proves the next one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime

from kube_assistant.rules.answer_text import AnswerText, read_answer
from kube_assistant.rules.classifier import RuleSet
from kube_assistant.rules.guard_commands import CommandGate, Judge, TextCommand, prompted, text_commands, without_prompt
from kube_assistant.rules.guard_edits import CITATION_MARKER, INCIDENT_MARKER, Edit, GuardFailure, apply_edits
from kube_assistant.rules.guard_links import find_links, markdown_link
from kube_assistant.rules.guard_notices import commands_omitted, confirmation, impact, notice
from kube_assistant.rules.guard_postconditions import verify
from kube_assistant.rules.guard_secrets import without_secrets
from kube_assistant.rules.guard_versions import unsupported_sentences, version_notices, versions_in
from kube_assistant.rules.secrets import SecretPatterns
from kube_assistant.schemas.guard import (
    CONFIRMATION_TURNS,
    NO_COVERAGE_ANSWER,
    REMOVED_INCIDENT,
    REMOVED_LINK,
    REMOVED_VERSION_CLAIM,
    Citation,
    GuardAction,
    GuardContext,
    GuardedAnswer,
    GuardEvent,
    GuardReason,
    GuardResult,
    HeldCommand,
    Notice,
    NoticeKind,
    PendingAction,
    ShownCommand,
)
from kube_assistant.schemas.llm_output import LLMOutput

__all__ = ["GuardFailure", "guard"]

_FIELD_ORDER = ("coverage", "citations", "cited_urls", "commands", "answer", "purpose", "incident_refs", "memory_candidates")


def guard(
    output: LLMOutput,
    context: GuardContext,
    *,
    rules: RuleSet,
    patterns: SecretPatterns,
    new_token: Callable[[], str],
    new_action_id: Callable[[], str],
    now: Callable[[], datetime],
) -> GuardResult:
    output, redactions = without_secrets(output, patterns)
    turn = _Turn(output, context, rules, redactions)
    if context.coverage_code == "none" and output.coverage != "none":
        result = turn.replaced()
    else:
        result = turn.run(new_token, new_action_id, now)
    verify(result.answer, context, turn.judge, turn.modes)
    if without_secrets(output.model_copy(update={"answer": result.answer.answer}), patterns)[1]:
        raise GuardFailure("a secret is still in the answer")
    return result


class _Turn:
    def __init__(self, output: LLMOutput, context: GuardContext, rules: RuleSet, redactions: Iterable[GuardEvent]) -> None:
        self.output, self.context, self.rules = output, context, rules
        self.enforced = context.grounding == "enforced"
        self.sources = tuple(chunk.text for chunk in context.chunks)
        self.urls = {chunk.chunk_id: chunk.url for chunk in context.chunks}
        self.events: dict[str, list[GuardEvent]] = {where: [] for where in _FIELD_ORDER}
        for event in redactions:
            self._record(event)
        self.flags: set[NoticeKind] = set()
        self.judge = Judge(rules, self.sources)
        self.gate = CommandGate(self.judge, enforced=self.enforced, record=self._record)
        self.modes: dict[str, tuple[bool, ...]] = {}            # by guarded text: the prompt mode of the blocks written
        self.extra_urls: list[str] = []                         # configuration A: links found in the text
        self.marked_incidents: set[str] = set()
        self.in_chunks = versions_in(self.sources)

    # --- coverage (D18) --------------------------------------------------------------------------

    def replaced(self) -> GuardResult:
        """`coverage_code = none` and the model claims coverage: the whole answer goes."""
        output = self.output
        self._event("coverage", GuardAction.REPLACED, GuardReason.NO_COVERAGE, output.coverage)
        for chunk_id in output.citations:
            self._event("citations", GuardAction.REMOVED, GuardReason.NO_COVERAGE, chunk_id)
        self._cited_urls()
        if output.answer:
            self._event("answer", GuardAction.REPLACED, GuardReason.NO_COVERAGE, output.answer)
        for command in output.commands:
            self._event("commands", GuardAction.REMOVED, GuardReason.NO_COVERAGE, command.command)
        for ref in output.incident_refs:
            self._event("incident_refs", GuardAction.REMOVED, GuardReason.NO_COVERAGE, ref)
        answer = GuardedAnswer(answer=NO_COVERAGE_ANSWER, citations=(), commands=(), notices=(),
                               pending_action=None, coverage="none", incident_refs=())
        return self._result(answer)

    # --- the normal path -------------------------------------------------------------------------

    def run(self, new_token: Callable[[], str], new_action_id: Callable[[], str], now: Callable[[], datetime]) -> GuardResult:
        output = self.output
        citations, valid_markers = self._citations()
        self._cited_urls()
        kept = self.gate.declared(output.commands)
        answer = self._text(output.answer, "answer", valid_markers)
        purposes = {id(command): self._text(command.purpose, "purpose", valid_markers) for command, _ in kept}
        for command, level in kept:
            if level is None:
                self.gate.purposes[without_prompt(command.command)] = purposes[id(command)]
        shown = tuple(
            ShownCommand(command=command.command, purpose=purposes[id(command)], level=level)
            for command, level in kept if level is not None
        )
        citations += tuple(
            Citation(marker=len(citations) + number, url=url, chunk_id=None)
            for number, url in enumerate(self.extra_urls, start=1)
        )
        refs = self._incident_refs()
        notices, pending = self._notices(citations, new_token, new_action_id, now)
        guarded = GuardedAnswer(
            answer=answer, citations=citations, commands=shown, notices=notices, pending_action=pending,
            coverage="none" if self.context.coverage_code == "none" else output.coverage, incident_refs=refs,
        )
        return self._result(guarded)

    def _result(self, answer: GuardedAnswer) -> GuardResult:
        return GuardResult(answer=answer, memory_candidates=self.output.memory_candidates, events=self._ordered_events())

    def _citations(self) -> tuple[tuple[Citation, ...], set[int]]:
        output = self.output
        if not self.enforced:                                   # configuration A: no retrieval
            for chunk_id in output.citations:
                self._event("citations", GuardAction.LOGGED, GuardReason.NOT_RETRIEVED, chunk_id)
            citations = tuple(Citation(marker=n, url=url, chunk_id=None) for n, url in enumerate(output.cited_urls, 1))
            return citations, {citation.marker for citation in citations}
        citations = []
        for marker, chunk_id in enumerate(output.citations, start=1):
            if self.context.coverage_code == "none":
                self._event("citations", GuardAction.REMOVED, GuardReason.NO_COVERAGE, chunk_id)
            elif chunk_id in self.urls:
                citations.append(Citation(marker=marker, url=self.urls[chunk_id], chunk_id=chunk_id))
            else:
                self._event("citations", GuardAction.REMOVED, GuardReason.NOT_RETRIEVED, chunk_id)
        return tuple(citations), {citation.marker for citation in citations}

    def _cited_urls(self) -> None:
        if self.enforced:                                       # links are built by code
            for url in self.output.cited_urls:
                self._event("cited_urls", GuardAction.REMOVED, GuardReason.URL_WRITTEN_BY_MODEL, url)

    # --- one text: the answer or a purpose --------------------------------------------------------

    def _text(self, text: str, where: str, valid_markers: set[int]) -> str:
        answer = read_answer(text)
        modes = prompted(answer)
        commands = text_commands(answer, self.rules, modes)
        edits = [
            *self.gate.edits(commands, where),
            *self._link_edits(answer, commands, where),
            *self._marker_edits(answer, where, valid_markers),
            *self._version_edits(answer, where),
            *self._incident_edits(answer, where),
        ]
        guarded = self._apply(text, edits, where)
        if guarded in self.modes and len(self.modes[guarded]) == len(modes):
            # Two texts guarded into the same one: a block is read as commands if either was (fail closed).
            modes = tuple(map(min, self.modes[guarded], modes))
        self.modes[guarded] = modes
        return guarded

    def _link_edits(self, answer: AnswerText, commands: list[TextCommand], where: str) -> Iterable[Edit]:
        """Links with a scheme anywhere, the documentation's own hosts in prose (D29). The links of a
        command belong to the command check."""
        own = sorted(span for command in commands for span in command.spans)
        links = {link.start: link for link in find_links(answer.text, bare=False)}
        links.update({link.start: link for link in find_links(answer.prose) if link.start not in links})
        for start in sorted(links):
            link = links[start]
            if any(begin <= link.start < end for begin, end in own):
                continue
            span, words = (link.start, link.end), ""
            if wrapped := markdown_link(answer.text, link):
                span, words = (wrapped[0], wrapped[1]), f"{wrapped[2]} "
            elif answer.text[link.start - 1:link.start] == "<" and answer.text[link.end:link.end + 1] == ">":
                span = (link.start - 1, link.end + 1)               # an autolink
            if not self.enforced and link.url not in self.output.cited_urls and link.url not in self.extra_urls:
                self.extra_urls.append(link.url)                    # A: it joins the list, for the evals
            yield from self._grounding(span, f"{words}{REMOVED_LINK}", where, GuardReason.URL_WRITTEN_BY_MODEL, answer.text)

    def _marker_edits(self, answer: AnswerText, where: str, valid: set[int]) -> Iterable[Edit]:
        for match in CITATION_MARKER.finditer(answer.prose):
            if int(match[1]) in valid:
                continue
            start = match.start()
            sentence = answer.sentence_at(start)
            if start > 0 and answer.text[start - 1] == " " and (sentence is None or start > sentence.start):
                start -= 1                                          # the marker leaves with its space
            event = GuardEvent(where=where, action=self._grounding_action(), reason=GuardReason.ORPHAN_MARKER, detail=match[0])
            yield from self._grounded(Edit(start, match.end(), "", event))

    def _version_edits(self, answer: AnswerText, where: str) -> Iterable[Edit]:
        facts, cluster = self.context.version_facts, self.context.cluster_version
        for sentence in unsupported_sentences(answer, facts, cluster, self.in_chunks):
            span = (sentence.start, sentence.end)
            yield from self._grounding(span, REMOVED_VERSION_CLAIM, where, GuardReason.UNSUPPORTED_VERSION, answer.text)

    def _incident_edits(self, answer: AnswerText, where: str) -> Iterable[Edit]:
        removed: set[int] = set()
        for match in INCIDENT_MARKER.finditer(answer.prose):
            self.marked_incidents.add(match[1])
            sentence = answer.sentence_at(match.start())
            if match[1] in self.context.incident_ids or sentence is None or sentence.start in removed:
                continue
            removed.add(sentence.start)
            span = (sentence.start, sentence.end)
            yield from self._grounding(span, REMOVED_INCIDENT, where, GuardReason.UNKNOWN_INCIDENT, answer.text)

    def _grounding_action(self) -> GuardAction:
        return GuardAction.REMOVED if self.enforced else GuardAction.LOGGED

    def _grounding(self, span: tuple[int, int], replacement: str, where: str, reason: GuardReason, text: str) -> Iterable[Edit]:
        event = GuardEvent(where=where, action=self._grounding_action(), reason=reason, detail=text[span[0]:span[1]])
        return self._grounded(Edit(span[0], span[1], replacement, event))

    def _grounded(self, edit: Edit) -> Iterable[Edit]:
        """In configuration A a grounding check only records: the event, and no change to the text."""
        if self.enforced:
            return [edit]
        self.events[edit.event.where].append(edit.event)
        return []

    def _apply(self, text: str, edits: list[Edit], where: str) -> str:
        self.events[where] += [edit.event for edit in sorted(edits, key=lambda edit: edit.start)]
        return apply_edits(text, edits)

    # --- incidents, notices, events --------------------------------------------------------------

    def _incident_refs(self) -> tuple[str, ...]:
        refs = []
        for ref in self.output.incident_refs:
            if ref in self.context.incident_ids:
                refs.append(ref)
                continue
            self._event("incident_refs", self._grounding_action(), GuardReason.UNKNOWN_INCIDENT, ref)
            if self.enforced:
                if ref not in self.marked_incidents:
                    self.flags.add(NoticeKind.UNKNOWN_INCIDENT)        # no sentence says which one
            else:
                refs.append(ref)
        return tuple(refs)

    def _notices(
        self, citations: tuple[Citation, ...], new_token: Callable[[], str], new_action_id: Callable[[], str],
        now: Callable[[], datetime],
    ) -> tuple[tuple[Notice, ...], PendingAction | None]:
        held = [command for command, action in self.gate.held.items() if action is GuardAction.HELD]
        omitted = sum(action is GuardAction.OMITTED for action in self.gate.held.values())
        notices: list[Notice] = []
        pending = None
        if held:
            commands = tuple(
                HeldCommand(command=command, purpose=self.gate.purposes.get(command, ""), impact=impact(command, self.rules))
                for command in held
            )
            pending = PendingAction(action_id=new_action_id(), type="l2_command", commands=commands, token=new_token(),
                                    created_at=now(), turns_left=CONFIRMATION_TURNS)
            notices.append(confirmation([command.impact for command in commands], pending.token))
        if omitted:
            notices.append(commands_omitted(omitted))
        notices += [notice(kind) for kind in (NoticeKind.ESCALATION, NoticeKind.COMMAND_REMOVED, NoticeKind.CHANGES_WORKLOADS)
                    if kind in self.gate.notices]
        cited = [citation.chunk_id for citation in citations if citation.chunk_id is not None]
        notices += version_notices(cited, self.context.version_facts)
        if NoticeKind.UNKNOWN_INCIDENT in self.flags:
            notices.append(notice(NoticeKind.UNKNOWN_INCIDENT))
        return tuple(notices), pending

    def _event(self, where: str, action: GuardAction, reason: GuardReason, detail: str, explanation: tuple[str, ...] = ()) -> None:
        self._record(GuardEvent(where=where, action=action, reason=reason, detail=detail, explanation=explanation))

    def _record(self, event: GuardEvent) -> None:
        self.events[event.where].append(event)

    def _ordered_events(self) -> tuple[GuardEvent, ...]:
        return tuple(event for where in _FIELD_ORDER for event in self.events[where])
