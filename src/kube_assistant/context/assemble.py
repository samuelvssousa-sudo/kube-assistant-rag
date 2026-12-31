"""Step 6: the messages that go to the model (docs/02-architecture.md §3, §4, D80 to D82).

A pure function: the same input gives the same bytes, and so the same recording (D78). There are two messages. The
system one is the prompt. The user one has everything else, each thing in its block, from the most stable to the
question, which is last. The earlier turns are a block too, never messages of the assistant.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC

from kube_assistant.context.blocks import Block, render
from kube_assistant.context.errors import ContextTooLarge
from kube_assistant.context.settings import ContextSettings, fixed_texts
from kube_assistant.prompts import Prompt
from kube_assistant.rules import describe
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.context import BlockName, BlockSize, ContextTrace
from kube_assistant.schemas.incident import Incident
from kube_assistant.schemas.llm import Message
from kube_assistant.schemas.memory import Summary, Turn, TurnContext
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.profile import ProfileFact
from kube_assistant.schemas.retrieval import RetrievalResult
from kube_assistant.schemas.version_fact import VersionFact
from kube_assistant.strict_model import StrictModel

NO_PASSAGES = "none: nothing in the documentation matches this message"         # §3.4


class Assembled(StrictModel):
    """``chunks`` and ``version_facts`` are the ones the model reads: the guard must get these, and not all that was
    retrieved, or it would accept a citation of a passage that was left out."""

    messages: tuple[Message, ...]
    chunks: tuple[Chunk, ...]
    version_facts: tuple[VersionFact, ...]
    trace: ContextTrace


def assemble(
    turn_context: TurnContext, retrieval_result: RetrievalResult, version_facts: Sequence[VersionFact],
    preprocessed: Preprocessed, prompt: Prompt, settings: ContextSettings,
) -> Assembled:
    """Raises ContextTooLarge. What is left out, until it fits: the oldest turns, one by one, and then the passages of
    the worst rank, one by one, with their version facts. Never the last passage, nor anything else."""
    ranked = sorted(retrieval_result.chunks, key=lambda each: each.rank)
    if not {fact.chunk_id for fact in version_facts} <= {each.chunk.chunk_id for each in ranked}:
        raise ValueError("a version fact must belong to a retrieved chunk")
    # With coverage `none`, what was retrieved is not relevant, and the model gets none of it (§3.4, D18).
    given = [each.chunk for each in ranked] if retrieval_result.coverage_code == "some" else []
    if retrieval_result.coverage_code == "some" and not given:
        raise ValueError("coverage `some` needs a retrieved chunk")

    profile, incidents = _profile(turn_context.profile), _incidents(turn_context.incidents)
    summary, message = _summary(turn_context.summary), _message(preprocessed)
    fixed, chunks, turns = fixed_texts(prompt), given, turn_context.window
    while True:
        facts = _facts_of(chunks, version_facts)
        blocks = [*profile, *incidents, *_version_facts(chunks, facts), _rendered(_passages(chunks)), *summary,
                  *_conversation(turns), message]
        content = "\n\n".join(text for _, text in blocks)
        estimated = settings.tokens(*fixed, content)
        if estimated <= settings.max_input_tokens:
            break
        if turns:
            turns = turns[1:]
        elif len(chunks) > 1:
            chunks = chunks[:-1]
        else:
            raise ContextTooLarge(estimated, settings.max_input_tokens)

    messages = (Message(role="system", content=prompt.text), Message(role="user", content=content))
    return Assembled(
        messages=messages, chunks=tuple(chunks), version_facts=facts,
        trace=ContextTrace(
            prompt=prompt.name, prompt_sha256=prompt.sha256, messages_sha256=_sha256(messages), estimated_tokens=estimated,
            budget_tokens=settings.max_input_tokens,
            blocks=tuple(BlockSize(name=name, tokens=settings.tokens(text)) for name, text in blocks),
            dropped_turns=len(turn_context.window) - len(turns),
            dropped_chunk_ids=tuple(chunk.chunk_id for chunk in given[len(chunks):]),
        ),
    )


def summary_messages(previous: Summary | None, turns: Sequence[Turn], prompt: Prompt) -> tuple[Message, ...]:
    """What the model reads to summarize ``turns``. They are data here too, with the same blocks (D81)."""
    blocks = [*_summary(previous), *_conversation(turns)]
    return (Message(role="system", content=prompt.text), Message(role="user", content="\n\n".join(text for _, text in blocks)))


def _sha256(messages: Sequence[Message]) -> str:
    """As a recording writes them (llm/recording.py)."""
    text = json.dumps([each.model_dump(mode="json") for each in messages], sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- the blocks, in their order --------------------------------------------------------------------
# Each one is its name and its text. One with nothing to say isn't there, except the passages: that there are none is
# something the model has to know.

Rendered = tuple[BlockName, str]


def _rendered(block: Block) -> Rendered:
    return block.name, render(block)


def _profile(facts: Sequence[ProfileFact]) -> list[Rendered]:
    lines = tuple(f"{fact.key}: {fact.value} (the user's words: {fact.source_excerpt})" for fact in facts)
    return [_rendered(Block(BlockName.PROFILE, lines))] if lines else []


def _incidents(incidents: Sequence[Incident]) -> list[Rendered]:
    blocks = tuple(
        Block(BlockName.INCIDENT, (
            f"date: {each.occurred_at.astimezone(UTC).date().isoformat()}",
            f"service: {each.service}",
            f"symptom: {each.symptom}",
            f"root cause: {each.root_cause}",
            f"fix: {each.fix or 'not known yet'}",
            f"evidence: {each.evidence}",
        ), (("id", each.incident_id),))
        for each in incidents
    )
    return [_rendered(Block(BlockName.INCIDENTS, blocks))] if blocks else []


def _facts_of(chunks: Sequence[Chunk], facts: Sequence[VersionFact]) -> tuple[VersionFact, ...]:
    kept = {chunk.chunk_id for chunk in chunks}
    return tuple(fact for fact in facts if fact.chunk_id in kept)


def _version_facts(chunks: Sequence[Chunk], facts: Sequence[VersionFact]) -> list[Rendered]:
    ref = {chunk.chunk_id: _ref(rank) for rank, chunk in enumerate(chunks, start=1)}
    lines = tuple(f"{ref[fact.chunk_id]}: {describe(fact)}" for fact in facts)
    return [_rendered(Block(BlockName.VERSION_FACTS, lines))] if lines else []


def _passages(chunks: Sequence[Chunk]) -> Block:
    passages = tuple(
        Block(BlockName.PASSAGE, (chunk.text,),
              (("ref", _ref(rank)), ("id", chunk.chunk_id), ("title", _page_title(chunk)), ("url", chunk.url)))
        for rank, chunk in enumerate(chunks, start=1)
    )
    return Block(BlockName.PASSAGES, passages or (NO_PASSAGES,))


def _ref(rank: int) -> str:
    """Not a bare number: beside a passage, the model would take it for the marker `[3]`, a place in `citations` (D81)."""
    return f"P{rank}"


def _page_title(chunk: Chunk) -> str:
    """The first of the path of titles that begins the text of every chunk: `Pod Lifecycle › Container restarts`."""
    return chunk.text.partition("\n")[0].partition(" › ")[0]


def _summary(summary: Summary | None) -> list[Rendered]:
    if summary is None:
        return []
    return [_rendered(Block(BlockName.SUMMARY, (summary.text,), (("derived", "true"),)))]


def _conversation(turns: Sequence[Turn]) -> list[Rendered]:
    blocks = tuple(
        Block(BlockName.TURN, (Block(BlockName.USER, (turn.user,)), Block(BlockName.ASSISTANT, (turn.assistant,))),
              (("n", str(turn.number)),))
        for turn in turns
    )
    return [_rendered(Block(BlockName.CONVERSATION, blocks))] if blocks else []


def _message(preprocessed: Preprocessed) -> Rendered:
    """All of the message, character by character: the pasted parts only get their delimiters."""
    text, parts, position = preprocessed.text, [], 0
    for pasted in preprocessed.pasted:
        parts += [text[position:pasted.start],
                  Block(BlockName.PASTED, (text[pasted.start:pasted.end],), (("kind", pasted.kind),))]
        position = pasted.end
    return _rendered(Block(BlockName.MESSAGE, (*parts, text[position:]), separator=""))
