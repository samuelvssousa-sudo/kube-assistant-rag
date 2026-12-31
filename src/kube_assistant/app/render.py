"""Draws a ``Reply`` (docs/02-architecture.md D96): in Markdown for the browser, and in plain text for the terminal. Pure.

Both show the same things, in the same order: the text, the commands with their level, what waits for a confirmation, the
notices, and the sources. It decides nothing: the level, the notices and the links come in the ``Reply``. Every text goes
through ``markup``, the fixed ones too, because some of them quote the user or the model.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

from kube_assistant.app import markup
from kube_assistant.schemas.attribution import ATTRIBUTION, LICENSE_URL
from kube_assistant.schemas.guard import ShownCommand
from kube_assistant.schemas.reply import ASKS, Reply, Source
from kube_assistant.schemas.turn_trace import TurnTrace


@dataclass(frozen=True)
class Drawing:
    """The parts of a reply, ready to show, in their order. An empty one is not there."""

    answer: str                             # the text and the commands
    confirmation: str
    notices: str
    sources: str

    def __str__(self) -> str:
        return "\n\n".join(part for part in astuple(self) if part)


def render_markdown(reply: Reply) -> str:
    return str(draw_markdown(reply))


def draw_markdown(reply: Reply) -> Drawing:
    links = {f"[{each.marker}]": each.url for each in reply.sources if each.marker is not None}
    asked, notices = _notices(reply)
    return Drawing(
        answer="\n\n".join([markup.markdown(reply.text, links), *map(_markdown_command, reply.commands)]),
        confirmation="\n\n".join(["**Confirmation needed**", *map(markup.markdown, asked)]) if asked else "",
        notices="\n\n".join(f"**Note:** {markup.markdown(each)}" for each in notices),
        sources="\n".join([f"**{_sources_title(reply)}**", "", *map(_markdown_source, reply.sources), "",
                           f"{ATTRIBUTION} ({markup.link('license', LICENSE_URL)})"]) if reply.sources else "")


def _markdown_command(shown: ShownCommand) -> str:
    return (f"**{_level(shown)}:** {markup.markdown(_one_line(shown.purpose))}\n\n"
            f"{markup.code_block(markup.clean(shown.command), 'shell')}")


def _markdown_source(source: Source) -> str:
    link = markup.link(markup.clean(source.title), source.url)
    return f"- {link}" if source.marker is None else f"- &#91;{source.marker}&#93; {link}"


def render_plain(reply: Reply) -> str:
    asked, notices = _notices(reply)
    return str(Drawing(
        answer="\n\n".join([markup.plain(reply.text), *map(_plain_command, reply.commands)]),
        confirmation="\n".join(["Confirmation needed:", *map(markup.plain, asked)]) if asked else "",
        notices="\n\n".join(f"Note: {markup.plain(each)}" for each in notices),
        sources="\n".join([f"{_sources_title(reply)}:", *map(_plain_source, reply.sources), f"{ATTRIBUTION} ({LICENSE_URL})"])
        if reply.sources else ""))


def _plain_command(shown: ShownCommand) -> str:
    return f"{_level(shown)}: {markup.plain(_one_line(shown.purpose))}\n{markup.indented(markup.clean(shown.command))}"


def _plain_source(source: Source) -> str:
    marker = "-" if source.marker is None else f"[{source.marker}]"
    return f"{marker} {markup.clean(source.title)}\n{markup.indented(source.url)}"


def _notices(reply: Reply) -> tuple[list[str], list[str]]:
    """What asks for a confirmation, and the others."""
    return [each.text for each in reply.notices if each.kind in ASKS], [each.text for each in reply.notices if each.kind not in ASKS]


def _sources_title(reply: Reply) -> str:
    """A page without a number was read, and supports no sentence that anybody can point at (D89)."""
    return "Sources" if any(each.marker is not None for each in reply.sources) else "Pages read for this answer, which it doesn't cite"


def _level(shown: ShownCommand) -> str:
    return f"{shown.level} · {shown.level.meaning}"


def _one_line(text: str) -> str:
    return " ".join(text.split())


# --- for `--debug` -------------------------------------------------------------------------------------

def render_debug(trace: TurnTrace) -> str:
    """Numbers and IDs, and nothing that anybody wrote. The tokens are of the call that answered: the one that summarizes
    is only in the ledger."""
    steps = ", ".join(f"{step} {ms}" for step, ms in trace.latency_ms.items() if step != "total")
    lines = [f"trace {trace.trace_id}", f"{trace.latency_ms['total']} ms: {steps}"]
    if trace.llm is not None:
        call = trace.llm.call
        lines.append(f"{call.model}: {call.outcome}, with no tokens and no cost known" if call.cost_usd is None else
                     f"{call.model}: {call.input_tokens} tokens in ({call.cached_tokens} cached), {call.output_tokens} out, "
                     f"US$ {call.cost_usd:.6f}")
    if trace.error is not None:
        lines.append(f"error: {trace.error.type} in {trace.error.step}")
    return "\n".join(lines)
