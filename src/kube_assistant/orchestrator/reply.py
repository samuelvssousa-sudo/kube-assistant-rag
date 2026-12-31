"""Step 10: the parts of the reply (docs/02-architecture.md §3, D84, D89). It is made before the turn is written, so a
reply that can't be made leaves nothing behind."""

from __future__ import annotations

from collections.abc import Sequence

from kube_assistant.orchestrator.failures import CONFIRMATION_NOT_STORED
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.guard import GuardedAnswer, NoticeKind, Pending
from kube_assistant.schemas.reply import ConfirmationRequest, Reply, ReplyNotice, Source


def fixed_reply(text: str) -> Reply:
    return Reply(kind="fixed", text=text)


def answer_reply(answer: GuardedAnswer, passages: Sequence[Chunk], offered: Pending | None) -> Reply:
    """``passages``: what the model read. ``offered``: what this turn puts in the slot, if anything."""
    return Reply(
        kind="answer", text=answer.answer, sources=_sources(answer, passages), commands=answer.commands,
        notices=[ReplyNotice(kind=each.kind, text=each.text) for each in answer.notices], coverage=answer.coverage,
        confirmation=None if offered is None else ConfirmationRequest(type=offered.type, token=offered.token),
    )


def unsaved_reply(answer: GuardedAnswer, passages: Sequence[Chunk], why: ReplyNotice) -> Reply:
    """An answer that the memory couldn't keep (§3.7). ``answer``: as the guard gave it, with no notice of the memory,
    which would say that something was saved. What the guard held can't be confirmed, so it isn't offered."""
    kept = [ReplyNotice(kind=each.kind, text=each.text) for each in answer.notices if each.kind is not NoticeKind.CONFIRMATION]
    lost = [] if answer.pending_action is None else [CONFIRMATION_NOT_STORED]
    return Reply(kind="answer", text=answer.answer, sources=_sources(answer, passages), commands=answer.commands,
                 notices=[*kept, why, *lost], coverage=answer.coverage)


def _sources(answer: GuardedAnswer, passages: Sequence[Chunk]) -> list[Source]:
    """The page of each `[n]`. An answer that says it used the documentation and cites nothing gets the pages that the
    model read, without a number: the attribution is not left to the model (D89)."""
    if answer.citations or answer.coverage == "none":
        titles = {chunk.chunk_id: chunk.title for chunk in passages}
        return [Source(marker=each.marker, url=each.url, title=titles.get(each.chunk_id, each.url)) for each in answer.citations]
    pages = {chunk.url: chunk.title for chunk in reversed(passages)}               # of two with one address, the first
    return [Source(marker=None, url=url, title=pages[url]) for url in dict.fromkeys(chunk.url for chunk in passages)]
