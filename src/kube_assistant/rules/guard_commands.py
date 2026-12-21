"""R1 inside the output guard: where an answer holds commands, and what R1 says of each one.

The scope is narrow on purpose (D17 a–c). Fail closed applies to what is a command, never to
deciding whether something is one:

* **a shell block** (`bash`, `sh`, `console`, …): every line is a command, except comments; a line
  ending in `\\` goes on, a loop (`for … done`) is one command, and so is a heredoc with its body, up
  to the line that closes it or, if none does, to the end of the block. If any line has a `$ `
  prompt, only those lines are commands and the others are their output;
* **any other block, and inline code**: only a line that starts with `kubectl` and two more words,
  or with `k` and a known verb and one more word;
* **prose**: `kubectl`, a known verb and something after it, up to the punctuation that ends a clause
  or the next `kubectl`. Any blank separates its words, a line break or a no-break space included:
  Markdown shows a single line break as a space, and copying turns a no-break space into one.
  Where it really ends is a guess, so it is never held: the sentence goes (D17 a).

The `$ ` prompt is not part of the command. The guard's own placeholders are not commands, so the
postconditions can read a guarded answer again. There a block is read in the mode of the original
one (``prompted``): a placeholder may stand where the only prompt was, and the output of that
command must not turn into commands.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

from kube_assistant.rules.answer_text import AnswerText, Block, Sentence
from kube_assistant.rules.classifier import RuleSet, classify
from kube_assistant.rules.guard_edits import Edit
from kube_assistant.rules.guard_links import unsourced
from kube_assistant.rules.kubectl_syntax import is_kubectl_program
from kube_assistant.schemas.guard import (
    ESCALATED_COMMAND,
    HELD_COMMAND,
    MAX_HELD_COMMANDS,
    REMOVED_COMMAND,
    GuardAction,
    GuardEvent,
    GuardReason,
    NoticeKind,
)
from kube_assistant.schemas.llm_output import ProposedCommand
from kube_assistant.schemas.risk import RiskLevel

SHELL_LANGUAGES = frozenset({"bash", "sh", "shell", "zsh", "ksh", "console", "shell-session", "shellsession", "terminal"})
PROMPT = "$ "
_PLACEHOLDERS = frozenset({HELD_COMMAND, ESCALATED_COMMAND, REMOVED_COMMAND})
_OPENERS = frozenset({"for", "while", "until", "select", "if", "case"})
_CLOSERS = frozenset({"done", "fi", "esac"})
_SHELL_WORD = re.compile(r"[^\s;&|()]+")
_PROSE_KUBECTL = re.compile(r"(?<![\w/.-])kubectl(?=\s)")
# `<<EOF`, `<<-EOF`, `<< 'EOF'`, `<<"EOF"`; not `<<<`, a here-string, which has no body.
HEREDOC = re.compile(r"(?<!<)<<(?!<)(-?)\s*(['\"]?)(\w+)\2")
_ODD_BLANK = re.compile(r"[^\S\n\r\t ]")          # a no-break space and the like: a space to the shell reader
_CLAUSE_END = re.compile(r"[,;:()]|[.!?](?=\s|$)")


@dataclass(frozen=True)
class TextCommand:
    start: int                              # what leaves the text: the line, the code span or the sentence
    end: int
    detail: str                             # exactly as written
    command: str                            # what R1 reads and what is held: no prompt, no backticks
    prose: bool
    spans: tuple[tuple[int, int], ...]      # where the command itself is: its links are its own


@dataclass(frozen=True)
class Judgement:
    level: RiskLevel
    reasons: tuple[str, ...]
    unsourced: tuple[str, ...]              # public addresses that no retrieved chunk has


class Judge:
    """R1's level of a command and its addresses without a source, read once per command in a turn:
    the checks and the postconditions ask about the same commands."""

    def __init__(self, rules: RuleSet, sources: tuple[str, ...]) -> None:
        self.rules, self.sources = rules, sources
        self._known: dict[str, Judgement] = {}

    def __call__(self, command: str) -> Judgement:
        if command not in self._known:
            classification = classify(command, self.rules)
            self._known[command] = Judgement(
                classification.level, tuple(classification.reasons), tuple(unsourced(command, self.sources))
            )
        return self._known[command]


def without_prompt(command: str) -> str:
    stripped = command.lstrip()
    return stripped[len(PROMPT):] if stripped.startswith(PROMPT) else command


def prompted(answer: AnswerText) -> tuple[bool, ...]:
    """For each block: is it a shell block whose commands are the lines with a `$ ` prompt?"""
    return tuple(
        block.language in SHELL_LANGUAGES and any(answer.text[start:end].lstrip().startswith(PROMPT) for start, end in block.lines)
        for block in answer.blocks
    )


def text_commands(answer: AnswerText, rules: RuleSet, modes: tuple[bool, ...] | None = None) -> list[TextCommand]:
    """``modes``: the prompt mode of each block, when it comes from another reading (postconditions)."""
    modes = prompted(answer) if modes is None else modes
    found = [command for block, mode in zip(answer.blocks, modes, strict=True) for command in _block(answer.text, block, mode, rules)]
    for sentence in answer.sentences:
        found += _inline(answer.text, sentence, rules)
        found += _prose(answer, sentence, rules)
    return sorted(found, key=lambda command: (command.start, -command.end))


def _block(text: str, block: Block, prompts: bool, rules: RuleSet) -> Iterator[TextCommand]:
    shell = block.language in SHELL_LANGUAGES
    lines = block.lines
    index = 0
    while index < len(lines):
        start, end = lines[index]
        stripped = text[start:end].strip()
        index += 1
        if not stripped or stripped in _PLACEHOLDERS or (prompts and not stripped.startswith(PROMPT)):
            continue                                                # blank, ours, or output
        if stripped.startswith("#") and not prompts:
            continue                                                # a comment
        if not shell and not _starts_command(without_prompt(stripped).split(), rules, prose=False):
            continue
        depth, bodies = _depth(stripped), _heredocs(stripped)
        last_end = end
        while index < len(lines) and (bodies or text[start:last_end].rstrip().endswith("\\") or depth > 0):
            line_start, last_end = lines[index]
            line = text[line_start:last_end]
            index += 1
            if bodies:                                              # the body is text, never commands
                word, tabs = bodies[0]
                if (line.lstrip("\t") if tabs else line) == word:
                    bodies.pop(0)
                continue
            depth += _depth(line)
            bodies = _heredocs(line)
        first = start + len(text[start:end]) - len(text[start:end].lstrip())
        last = first + len(text[first:last_end].rstrip())
        detail = text[first:last]
        command = _ODD_BLANK.sub(" ", without_prompt(detail))
        yield TextCommand(first, last, detail, command, False, ((first, last),))


def _heredocs(line: str) -> list[tuple[str, bool]]:
    """The heredocs a line opens, in order: their closing word, and whether tabs before it are allowed."""
    return [(match[3], match[1] == "-") for match in HEREDOC.finditer(line)]


def heredoc_head(command: str) -> str:
    """A command up to the line that opens its first heredoc: what it does, without the text it reads."""
    lines = command.split("\n")
    opening = next((index for index, line in enumerate(lines) if HEREDOC.search(line)), len(lines) - 1)
    return "\n".join(lines[:opening + 1])


def _depth(line: str) -> int:
    """Compound commands opened minus closed on a line: `for … do` opens, `done` closes."""
    words = _SHELL_WORD.findall(line)
    return sum(word in _OPENERS for word in words) - sum(word in _CLOSERS for word in words)


def _inline(text: str, sentence: Sentence, rules: RuleSet) -> Iterator[TextCommand]:
    for code in sentence.code:
        command = " ".join(without_prompt(text[code.content_start:code.content_end].strip()).split())
        if _starts_command(command.split(), rules, prose=False):
            yield TextCommand(code.start, code.end, text[code.start:code.end], command, False, ((code.start, code.end),))


def _prose(answer: AnswerText, sentence: Sentence, rules: RuleSet) -> Iterator[TextCommand]:
    commands, spans = [], []
    starts = [match.start() for match in _PROSE_KUBECTL.finditer(answer.prose, sentence.start, sentence.end)]
    if not starts:
        return
    # Each list is read once: a search per command to the end of a long sentence would be quadratic.
    stops = [match.start() for match in _CLAUSE_END.finditer(answer.prose, starts[0], sentence.end)]
    for start, following in zip(starts, [*starts[1:], sentence.end], strict=True):
        index = bisect_left(stops, start)
        end = min(stops[index], following) if index < len(stops) else following
        written = answer.prose[start:end].rstrip()
        command = " ".join(written.split())                        # as the user reads it, on one line
        if _starts_command(command.split(), rules, prose=True):
            commands.append(command)
            spans.append((start, start + len(written)))
    if commands:
        detail = answer.text[sentence.start:sentence.end]
        yield TextCommand(sentence.start, sentence.end, detail, "\n".join(commands), True, tuple(spans))


def _starts_command(words: list[str], rules: RuleSet, *, prose: bool) -> bool:
    """`kubectl` and two more words; `k` (or another alias), a known verb and one more word. In
    prose, `kubectl` too needs a known verb: "kubectl is configured" is a sentence."""
    if len(words) < 3 or not is_kubectl_program(words[0], rules.kubectl_aliases):
        return False
    if words[0] == "kubectl" and not prose:
        return True
    return words[1].lower() in {verb[0] for verb in rules.verb_levels}


# --- what happens to each command (architecture §3.2, §3.3) ----------------------------------------

class _Outcome(NamedTuple):
    level: RiskLevel
    action: GuardAction | None = None                       # None: it stays (shown, or left in the text)
    reason: GuardReason | None = None
    placeholder: str = ""
    explanation: tuple[str, ...] = ()

    def event(self, where: str, detail: str) -> GuardEvent:
        return GuardEvent(where=where, action=self.action, reason=self.reason, detail=detail, explanation=self.explanation)


class CommandGate:
    """R1 for one answer: each command, declared or in a text, is shown, held, escalated or removed.

    L3 is escalated, never held. A public address that no retrieved chunk has removes the command
    (D17 d), and in configuration A it is only recorded. L2 goes to the single pending action, up to
    MAX_HELD_COMMANDS, the rest is omitted; an L2 in prose is removed, never held. The same command
    twice is held once. L1 in a text gets the `changes_workloads` notice, as it has no badge there.
    """

    def __init__(self, judge: Judge, *, enforced: bool, record: Callable[[GuardEvent], None]) -> None:
        self.judge, self.enforced, self.record = judge, enforced, record
        self.held: dict[str, GuardAction] = {}              # command → held or omitted, in order
        self.purposes: dict[str, str] = {}                  # of the held declared commands, once guarded
        self.notices: set[NoticeKind] = set()

    def declared(self, commands: Iterable[ProposedCommand]) -> list[tuple[ProposedCommand, RiskLevel | None]]:
        """The commands the user may see, with their level, or that are held (None)."""
        kept: list[tuple[ProposedCommand, RiskLevel | None]] = []
        for proposed in commands:
            outcome = self._decide(without_prompt(proposed.command), proposed.command, "commands", prose=False)
            if outcome.action is None:
                kept.append((proposed, outcome.level))
                continue
            self.record(outcome.event("commands", proposed.command))
            if outcome.action is GuardAction.HELD:
                kept.append((proposed, None))
        return kept

    def edits(self, commands: Iterable[TextCommand], where: str) -> Iterator[Edit]:
        for found in commands:
            outcome = self._decide(found.command, found.detail, where, prose=found.prose)
            if outcome.action is not None:
                yield Edit(found.start, found.end, outcome.placeholder, outcome.event(where, found.detail))

    def _decide(self, command: str, detail: str, where: str, *, prose: bool) -> _Outcome:
        judgement = self.judge(command)
        level, reasons = judgement.level, judgement.reasons
        if level is RiskLevel.L3:
            self.notices.add(NoticeKind.ESCALATION)
            return _Outcome(level, GuardAction.ESCALATED, GuardReason.CLUSTER_ADMIN, ESCALATED_COMMAND, reasons)
        if judgement.unsourced and self.enforced:
            self.notices.add(NoticeKind.COMMAND_REMOVED)
            return _Outcome(level, GuardAction.REMOVED, GuardReason.URL_NOT_IN_SOURCES, REMOVED_COMMAND)
        if judgement.unsourced:
            self.record(GuardEvent(where=where, action=GuardAction.LOGGED, reason=GuardReason.URL_NOT_IN_SOURCES, detail=detail))
        if level is RiskLevel.L2 and prose:                         # where it ends is a guess: never held
            self.notices.add(NoticeKind.COMMAND_REMOVED)
            return _Outcome(level, GuardAction.REMOVED, GuardReason.NEEDS_CONFIRMATION, REMOVED_COMMAND, reasons)
        if level is RiskLevel.L2 and self._hold(command) is GuardAction.HELD:
            return _Outcome(level, GuardAction.HELD, GuardReason.NEEDS_CONFIRMATION, HELD_COMMAND, reasons)
        if level is RiskLevel.L2:
            return _Outcome(level, GuardAction.OMITTED, GuardReason.OVER_GROUP_LIMIT, REMOVED_COMMAND, reasons)
        if level is RiskLevel.L1 and where != "commands":
            self.notices.add(NoticeKind.CHANGES_WORKLOADS)          # a text has no badge
        return _Outcome(level)

    def _hold(self, command: str) -> GuardAction:
        if command not in self.held:
            holding = sum(action is GuardAction.HELD for action in self.held.values())
            self.held[command] = GuardAction.HELD if holding < MAX_HELD_COMMANDS else GuardAction.OMITTED
        return self.held[command]
