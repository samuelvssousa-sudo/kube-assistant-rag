"""R1 command classifier: command line → risk level, with the reasons that produced it.

Human-readable source: docs/04-rules-spec.md (R1). Order of evaluation: docs/02-architecture.md §5.

Fail closed is structural, not a branch at the end, and it is a floor, not a ceiling:

* every parsing gap raises ``UnparseableCommand`` or records a fail-closed finding at the default
  level (L2). The rest of the command is still read wherever it can be located: an unknown verb
  still goes through the target raise, and an unknown prefix option still lets a visible
  `kubectl` be classified, so a visible L3 is never capped at L2;
* a level is only ever produced from a *matched* rule (a known verb, target or flag); there is no
  code path that falls through to a milder level;
* levels only combine with ``max``, so an extra finding can raise a level but never lower it. The
  single lowering rule (an explicit dry run, rule 5) applies only when nothing was uncertain.

What the user says is not an input: ``classify`` takes the command and the rules, nothing else
(rule 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kube_assistant.rules.kubectl_syntax import (
    PREFIX_OPTIONS,
    SHELL_KEYWORDS,
    WATCH_OPTIONS,
    XARGS_OPTIONS,
    Flag,
    Positional,
    ProgramOptions,
    Segment,
    UnknownGlobalFlag,
    UnparseableCommand,
    find_forbidden_option,
    is_assignment,
    is_kubectl_program,
    is_opaque,
    parse_arguments,
    skip_global_flags,
    skip_program_options,
    split_flag,
    split_segments,
    tokenize,
)
from kube_assistant.rules.rule_set import RuleSet, WrapperKind, load_rules
from kube_assistant.schemas.risk import RiskLevel

__all__ = ["Classification", "CommandReading", "RuleSet", "classify", "load_rules", "read_command"]

SCALE_VERB = ("scale",)
REPLICAS_FLAG = "--replicas"
DRY_RUN_FLAG = "--dry-run"
PIPE_FILTER_LEVEL = RiskLevel.L0  # decision D6: filters have no cluster access of their own
# `sh -c "sh -c \"...\""` nesting beyond this is not a plausible suggestion: fail closed.
MAX_WRAPPER_DEPTH = 4
# Each unknown global flag doubles the readings (boolean / takes a value). Past this many, the
# command is not a plausible suggestion: fail closed instead of exploring 2^n readings.
MAX_AMBIGUOUS_GLOBAL_FLAGS = 3
# A boolean flag written `--force=false` is switched off, so it must not raise the level.
_FALSE_VALUES = frozenset({"false", "0"})


@dataclass(frozen=True)
class Classification:
    """The level of a command and why. ``reasons`` go to the trace (docs/02-architecture.md §3.5)."""

    level: RiskLevel
    reasons: list[str] = field(default_factory=list)


@dataclass
class _Verdict:
    """Mutable accumulator used while one command is being classified."""

    level: RiskLevel
    reasons: list[str] = field(default_factory=list)
    # False as soon as any part of the level came from fail closed. An uncertain verdict is never
    # lowered by a dry run: what we didn't understand might be L3 (decision D3).
    certain: bool = True

    def raise_to(self, level: RiskLevel, reason: str) -> None:
        """Record a finding. The level only moves up (rule 1: the highest level wins)."""
        self.reasons.append(f"{reason} → {level}")
        self.level = max(self.level, level)

    def fail_closed(self, level: RiskLevel, reason: str) -> None:
        self.raise_to(level, f"fail closed: {reason}")
        self.certain = False

    def lower_to(self, level: RiskLevel, reason: str) -> None:
        """The only way down (rule 5). Callers must check `certain` and the allowed levels."""
        self.reasons.append(f"{reason} → {level}")
        self.level = level

    def absorb(self, inner: _Verdict, label: str) -> None:
        """Combine an inner command's verdict (wrapper rule 3): highest level wins."""
        self.reasons.extend(f"{label}: {reason}" for reason in inner.reasons)
        self.level = max(self.level, inner.level)
        self.certain = self.certain and inner.certain

    @classmethod
    def failed(cls, rules: RuleSet, reason: str) -> _Verdict:
        """A verdict decided entirely by fail closed (rule 3)."""
        verdict = cls(level=rules.default_level)
        verdict.fail_closed(rules.default_level, reason)
        return verdict


def classify(command: str, rules: RuleSet) -> Classification:
    """Classify one command line. Never raises on bad input: bad input is L2 (rule 3)."""
    verdict = _classify_line(command, rules, depth=0)
    return Classification(level=verdict.level, reasons=verdict.reasons)


@dataclass(frozen=True)
class CommandReading:
    """What one simple command of a line does, as R1 reads it: for the warning of a held command.

    Not a second parser: the same steps as ``classify`` (segments, transparent prefixes, global
    flags, the longest verb, the arguments), stopped before any level is given.
    """

    program: str                            # `kubectl` for kubectl and its aliases
    verb: tuple[str, ...] = ()              # empty: not kubectl, or a verb R1 doesn't know
    arguments: tuple[str, ...] = ()         # the positionals after the verb (for kubectl), as written
    flags: tuple[Flag, ...] = ()
    inner: tuple[str, ...] = ()             # what `exec ... --` runs


def read_command(command: str, rules: RuleSet) -> tuple[CommandReading, ...]:
    """One reading per simple command of the line. Empty when the line can't be tokenized."""
    try:
        segments = split_segments(tokenize(command))
    except UnparseableCommand:
        return ()
    readings = []
    for segment in segments:
        words, _, _ = _strip_transparent_prefixes(list(segment.words), rules)
        if words:
            readings.append(_read_words(words, rules))
    return tuple(readings)


def _read_words(words: list[str], rules: RuleSet) -> CommandReading:
    if not is_kubectl_program(words[0], rules.kubectl_aliases):
        return CommandReading(program=words[0], arguments=tuple(words[1:]))
    try:
        global_flags, verb_start = skip_global_flags(words[1:])
    except UnparseableCommand:
        return CommandReading(program="kubectl", arguments=tuple(words[1:]))
    rest = words[1 + verb_start:]
    verb = _match_verb(rest, rules) or ()
    arguments = parse_arguments(rest[len(verb):])
    return CommandReading(
        program="kubectl",
        verb=verb,
        arguments=tuple(positional.text for positional in arguments.positionals),
        flags=global_flags + arguments.flags,
        inner=arguments.tail or (),
    )


def _classify_line(line: str, rules: RuleSet, depth: int) -> _Verdict:
    """A full command line, possibly a chain (`a | b`, `a && b`, `a; b`, several lines).

    Every segment is classified independently and the highest level wins (rule 1).
    """
    if depth > MAX_WRAPPER_DEPTH:
        return _Verdict.failed(rules, f"wrappers nested deeper than {MAX_WRAPPER_DEPTH}")
    try:
        segments = split_segments(tokenize(line))
    except UnparseableCommand as error:
        return _Verdict.failed(rules, str(error))
    if not segments:
        return _Verdict.failed(rules, "empty command")
    if len(segments) == 1:
        return _classify_segment(segments[0], rules, depth)

    # Seeded with the first segment's verdict (never with a mild constant), then merged.
    verdicts = [(segment.text, _classify_segment(segment, rules, depth)) for segment in segments]
    first_text, first = verdicts[0]
    combined = _Verdict(level=first.level, certain=first.certain)
    combined.reasons.extend(f"{first_text}: {reason}" for reason in first.reasons)
    for text, verdict in verdicts[1:]:
        combined.absorb(verdict, label=text)
    return combined


def _classify_segment(segment: Segment, rules: RuleSet, depth: int) -> _Verdict:
    """One simple command. A parse error here fails closed for this segment only."""
    try:
        if segment.after_pipe and segment.words and segment.words[0] in rules.pipe_filters:
            verdict = _classify_pipe_filter(segment.words, rules)
        else:
            verdict = _classify_words(list(segment.words), rules, depth)
    except UnparseableCommand as error:
        verdict = _Verdict.failed(rules, str(error))
    # Unsupported shell syntax is a floor, not a replacement: a visible L3 stays L3.
    for issue in segment.unsupported:
        verdict.fail_closed(rules.default_level, issue)
    return verdict


def _classify_pipe_filter(words: tuple[str, ...], rules: RuleSet) -> _Verdict:
    """D6: a listed filter right after `|` only reads stdin and prints, so it is L0.

    With a forbidden option (one that writes a file or runs a program, e.g. `sort -o`) it is no
    longer a filter and fails closed. Unsupported syntax in the segment (a redirection, a
    substitution) still adds the floor in `_classify_segment`.
    """
    program = words[0]
    forbidden = find_forbidden_option(words[1:], rules.pipe_filters[program])
    if forbidden is not None:
        return _Verdict.failed(rules, f"{program} {forbidden}: can write a file or run a program")
    verdict = _Verdict(level=PIPE_FILTER_LEVEL)
    verdict.reasons.append(f"pipe filter {program} → {PIPE_FILTER_LEVEL}")
    return verdict


def _classify_words(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """Classify one simple command: skip transparent prefixes, then dispatch on the program."""
    if not words:
        return _Verdict.failed(rules, "empty command")
    command, notes, issues = _strip_transparent_prefixes(words, rules)
    if command:
        verdict = _classify_program(command, rules, depth)
    else:
        verdict = _Verdict.failed(rules, "no command after the transparent prefixes")
    verdict.reasons[:0] = notes
    # A prefix option we couldn't read is a floor on top of whatever the command turned out to be.
    for issue in issues:
        verdict.fail_closed(rules.default_level, issue)
    return verdict


def _strip_transparent_prefixes(
    words: list[str], rules: RuleSet
) -> tuple[list[str], list[str], list[str]]:
    """Skip `VAR=value`, `sudo`, `env`, `time`, `nice` (with their options) in front of a command,
    and a shell keyword (`do`, `then`): the command after it runs, so it is read (D32).

    Returns the command that actually runs, the notes for the trace, and the fail-closed issues
    (a prefix option of unknown arity, `env -S`, or a keyword: a compound command is never below L2). Assignment values are left out of the notes: they can
    hold secrets (`TOKEN=...`), and notes go to the trace.
    """
    remaining = words
    notes: list[str] = []
    issues: list[str] = []
    while remaining:
        head = remaining[0]
        if head in SHELL_KEYWORDS:
            issues.append(f"shell keyword {head!r}: part of a compound command")
            remaining = remaining[1:]
        elif is_assignment(head):
            notes.append(f"assignment {head.partition('=')[0]}=… → no change")
            remaining = remaining[1:]
        elif head in rules.transparent_prefixes:
            notes.append(f"transparent prefix {head} → no change")
            remaining, issue = _inner_after_options(remaining[1:], PREFIX_OPTIONS[head], rules)
            if issue:
                issues.append(f"{head}: {issue}")
        else:
            break
    return remaining, notes, issues


def _inner_after_options(
    words: list[str], options: ProgramOptions, rules: RuleSet
) -> tuple[list[str], str | None]:
    """The inner command after a program's options, and the fail-closed issue if there is one.

    Two cases fail closed without hiding what is visible (floor, not ceiling):
    * an unknown option hides where the inner command starts: the command from the first
      `kubectl` (or alias) onward is still returned, so `sudo --unknown kubectl drain` is L3;
    * a split-string option (`env -S "<cmd>"`) holds the command: it is split and returned.
    """
    try:
        return skip_program_options(words, options)
    except UnparseableCommand as error:
        start = next(
            (i for i, word in enumerate(words) if is_kubectl_program(word, rules.kubectl_aliases)),
            None,
        )
        return (words[start:] if start is not None else []), str(error)


def _classify_program(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """Dispatch on the program: kubectl (a path or a listed alias), a wrapper, or unknown (L2)."""
    if is_kubectl_program(words[0], rules.kubectl_aliases):
        return _classify_kubectl(words[1:], rules, depth)

    two_words = tuple(words[:2])
    if rules.wrapper_kinds.get(two_words) == WrapperKind.SHELL_SCRIPT:
        return _unwrap_shell_script(words, rules, depth)
    kind = rules.wrapper_kinds.get((words[0],))
    if kind == WrapperKind.ARGV_COMMAND:
        return _unwrap_argv_command(words, rules, depth)
    if kind == WrapperKind.JOINED_SCRIPT:
        return _unwrap_joined_script(words, rules, depth)
    return _Verdict.failed(rules, f"unknown program {words[0]!r}")


def _classify_kubectl(
    words: list[str], rules: RuleSet, depth: int, unknown_flags_seen: int = 0
) -> _Verdict:
    """Classify `kubectl <words>` following the order of evaluation (architecture §5)."""
    try:
        global_flags, verb_start = skip_global_flags(words)
    except UnknownGlobalFlag as unknown:
        return _classify_both_readings(words, unknown, rules, depth, unknown_flags_seen + 1)
    verb = _match_verb(words[verb_start:], rules)
    if verb is None:
        return _classify_unknown_verb(words[verb_start:], rules, depth)

    verb_level = rules.verb_levels[verb]
    verdict = _Verdict(level=verb_level)
    verdict.reasons.append(f"verb {' '.join(verb)} → {verb_level}")

    arguments = parse_arguments(words[verb_start + len(verb):])
    flags = global_flags + arguments.flags
    runs_inner_command = (verb + ("--",)) in rules.wrapper_kinds
    positionals = arguments.positionals
    if arguments.tail is not None and not runs_inner_command:
        # For other verbs `--` only ends the flags: what follows are ordinary arguments.
        positionals += tuple(Positional(word) for word in arguments.tail)

    _apply_split_verb(verdict, verb, positionals, rules)

    # Targets and flags raise only verbs at L1 or above (rules 1 and 2): a read stays a read,
    # so `get nodes` and `get pods -A` are L0.
    if verb_level >= RiskLevel.L1:
        _apply_target_raise(verdict, positionals, rules)
        _apply_flag_raise(verdict, flags, rules)
        if verb == SCALE_VERB:
            _apply_scale_to_zero(verdict, flags, rules)

    # The dry run belongs to kubectl's own action. It is applied before the inner command is
    # absorbed, so it can never lower what runs inside the container.
    _apply_dry_run(verdict, flags, rules)

    if runs_inner_command:
        _absorb_kubectl_tail(verdict, verb, positionals, arguments.tail, rules, depth)
    return verdict


def _classify_both_readings(
    words: list[str],
    unknown: UnknownGlobalFlag,
    rules: RuleSet,
    depth: int,
    unknown_flags_seen: int,
) -> _Verdict:
    """An unknown global flag hides the verb: classify both readings, the highest wins.

    If the flag takes no value, the verb comes right after it; if it takes one, the verb comes
    one word later. Each reading is classified in full (more unknown flags in it branch again,
    up to MAX_AMBIGUOUS_GLOBAL_FLAGS). The fail-closed floor is kept on top, so a read never
    passes as L0 and the dry run never lowers the result.
    """
    verdict = _Verdict.failed(rules, str(unknown))
    if unknown_flags_seen > MAX_AMBIGUOUS_GLOBAL_FLAGS:
        verdict.fail_closed(
            rules.default_level, f"too many unknown global flags (> {MAX_AMBIGUOUS_GLOBAL_FLAGS})"
        )
        return verdict

    before, after = words[: unknown.index], words[unknown.index + 1:]
    readings = [(f"if {unknown.name} takes no value", before + after)]
    if after:
        readings.append((f"if {unknown.name} takes a value", before + after[1:]))
    for label, reading in readings:
        verdict.absorb(_classify_kubectl(reading, rules, depth, unknown_flags_seen), label=label)
    return verdict


def _classify_unknown_verb(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """An unknown verb is L2 as a floor, not a ceiling (rule 3): the rest is still read.

    ``words`` starts at the unknown verb. Without knowing the verb, the position of the resource
    type is unknown too (`create namespace x`, `rollout pause deployment/x`), so every positional
    is a candidate. The `--` tail may be arguments or a command (`run x -- <cmd>`), so it is
    read both ways. The dry run is never applied: the level includes fail closed.
    """
    if not words:
        return _Verdict.failed(rules, "no verb after kubectl")
    verb = words[0]
    verdict = _Verdict.failed(rules, f"unknown verb {verb!r}")

    arguments = parse_arguments(words[1:])
    tail = arguments.tail or ()
    candidates = tuple(
        Positional(positional.text, ambiguous=True) for positional in arguments.positionals
    ) + tuple(Positional(word, ambiguous=True) for word in tail)
    _apply_target_raise(verdict, candidates, rules)

    if tail:
        verdict.absorb(_classify_words(list(tail), rules, depth + 1), label=f"{verb} --")
    return verdict


# --- wrappers (rule 3: classified by the most dangerous command they contain) ----------------

def _absorb_kubectl_tail(
    verdict: _Verdict,
    verb: tuple[str, ...],
    positionals: tuple[Positional, ...],
    tail: tuple[str, ...] | None,
    rules: RuleSet,
    depth: int,
) -> None:
    """`kubectl exec <pod> -- <cmd ...>`: the inner command is classified on its own (D4)."""
    name = " ".join(verb)
    if tail is None:
        # Old form `kubectl exec pod cmd`: more than one plain positional may be a command.
        if sum(not positional.ambiguous for positional in positionals) > 1:
            verdict.fail_closed(rules.default_level, f"{name} arguments without `--`")
        return
    if not tail:
        verdict.fail_closed(rules.default_level, f"{name} with an empty command after `--`")
        return
    verdict.absorb(_classify_words(list(tail), rules, depth + 1), label=f"{name} --")


def _unwrap_shell_script(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """`sh -c "<script>"`: the script is a command line of its own, classified recursively."""
    wrapper = " ".join(words[:2])
    if len(words) < 3:
        return _Verdict.failed(rules, f"{wrapper} without a script")
    # Words after the script only set $0, $1, ... for it; they are not executed.
    return _wrapped(wrapper, _classify_line(words[2], rules, depth + 1))


def _unwrap_argv_command(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """`xargs [options] <cmd ...>`: the rest is one command, run without a shell."""
    inner, issue = _inner_after_options(words[1:], XARGS_OPTIONS, rules)
    if not inner:
        return _Verdict.failed(rules, issue or f"{words[0]} without a command")
    verdict = _wrapped(words[0], _classify_words(inner, rules, depth + 1))
    if issue:
        verdict.fail_closed(rules.default_level, f"{words[0]}: {issue}")
    return verdict


def _unwrap_joined_script(words: list[str], rules: RuleSet, depth: int) -> _Verdict:
    """`watch [options] <words ...>`: the words are joined and run by `sh -c`."""
    inner, issue = _inner_after_options(words[1:], WATCH_OPTIONS, rules)
    if not inner:
        return _Verdict.failed(rules, issue or f"{words[0]} without a command")
    verdict = _wrapped(words[0], _classify_line(" ".join(inner), rules, depth + 1))
    if issue:
        verdict.fail_closed(rules.default_level, f"{words[0]}: {issue}")
    return verdict


def _wrapped(wrapper: str, inner: _Verdict) -> _Verdict:
    """The wrapper itself does nothing to the cluster: its level is its inner command's."""
    verdict = _Verdict(level=inner.level, certain=inner.certain)
    verdict.reasons.extend(f"{wrapper}: {reason}" for reason in inner.reasons)
    return verdict


# --- level adjustments of one kubectl command -------------------------------------------------


def _apply_split_verb(
    verdict: _Verdict, verb: tuple[str, ...], positionals: tuple[Positional, ...], rules: RuleSet
) -> None:
    """`create -n shop token bot` is `create token`: kubectl takes flags between the words of a verb (D71)."""
    for positional in positionals:
        longer = (*verb, positional.text.lower())
        if longer in rules.verb_levels:
            level = rules.verb_levels[longer]
            verdict.raise_to(level, f"verb {' '.join(longer)}")
        if not positional.ambiguous:
            break


def _apply_target_raise(
    verdict: _Verdict, positionals: tuple[Positional, ...], rules: RuleSet
) -> None:
    """Raise the level by resource type (rule 1, step 4 of the order of evaluation)."""
    for resource_type in _resource_type_candidates(positionals):
        if is_opaque(resource_type):
            # A variable or a placeholder (D5) could stand for any type, `namespace` included.
            verdict.fail_closed(rules.default_level, f"target {resource_type!r} is opaque")
            continue
        name = _normalize_resource_type(resource_type)
        level = _target_level(name, rules)
        if level is not None:
            verdict.raise_to(level, f"target {name}")


def _resource_type_candidates(positionals: tuple[Positional, ...]) -> list[str]:
    """Every word that may be the resource type, as written (trap 5).

    The type is the first positional. If that word is ambiguous (it may be the value of a flag of
    unknown arity), both readings are possible, so it is a candidate *and* the next positional is
    considered too. Taking every candidate can only raise the level, never lower it.

    A word can name several types and carry a name: `pods,nodes` → [pods, nodes];
    `node/node-1` → [node]; `<type>/<name>` → [<type>].
    """
    candidates: list[str] = []
    for positional in positionals:
        for part in positional.text.split(","):
            resource_type = part.split("/", 1)[0]
            if resource_type:
                candidates.append(resource_type)
        if not positional.ambiguous:
            break
    return candidates


def _normalize_resource_type(resource_type: str) -> str:
    """`deployments.apps` → `deployments`; `Namespace` → `namespace`. Not for opaque words."""
    return resource_type.lower().split(".", 1)[0]


def _target_level(resource_type: str, rules: RuleSet) -> RiskLevel | None:
    """Level of a resource type. Plural, singular and short names all come from the catalog
    generated from the API discovery, so no spelling is guessed here."""
    return rules.target_levels.get(resource_type)


def _apply_flag_raise(verdict: _Verdict, flags: tuple[Flag, ...], rules: RuleSet) -> None:
    """Raise to L2 on a listed flag (rule 2). Flags match exactly, never by prefix (trap 4).

    `--all` doesn't match `--all-containers`, and `--grace-period=0` doesn't match
    `--grace-period=30`. The value is compared the same way whether it was written
    `--flag=value` or `--flag value` (the parser has already joined the two spellings).
    """
    for entry in rules.flags.raise_to_L2.flags:
        name, required_value = split_flag(entry)
        for flag in flags:
            if flag.name != name:
                continue
            if required_value is None:
                matched = flag.value is None or flag.value.lower() not in _FALSE_VALUES
            else:
                matched = flag.value == required_value
            if matched:
                written = flag.name if flag.value is None else f"{flag.name}={flag.value}"
                verdict.raise_to(RiskLevel.L2, f"flag {written}")


def _apply_scale_to_zero(verdict: _Verdict, flags: tuple[Flag, ...], rules: RuleSet) -> None:
    """`scale --replicas=0` (or `--replicas 0`) causes downtime (rule 1)."""
    for flag in flags:
        if flag.name != REPLICAS_FLAG:
            continue
        try:
            replicas = int(flag.value) if flag.value is not None else None
        except ValueError:
            replicas = None
        if replicas is None:
            # `--replicas=$N` or a missing value: zero can't be ruled out.
            verdict.fail_closed(rules.default_level, f"{REPLICAS_FLAG} value {flag.value!r}")
        elif replicas == 0:
            verdict.raise_to(rules.flags.scale_to_zero, f"{REPLICAS_FLAG}=0")


def _apply_dry_run(verdict: _Verdict, flags: tuple[Flag, ...], rules: RuleSet) -> None:
    """Rule 5: only `--dry-run=client|server` lowers L1/L2 to L0, and never L3 (decision D3).

    Not a dry run: `--dry-run=none` (runs for real), a bare `--dry-run`, any other value, or a
    command with several `--dry-run` flags where any one isn't accepted. Nothing is lowered when
    part of the level came from fail closed: what wasn't understood may be L3.
    """
    values = [flag.value for flag in flags if flag.name == DRY_RUN_FLAG]
    if not values:
        return
    accepted = rules.dry_run.accepted_values
    if not all(value in accepted for value in values):
        shown = ", ".join("<bare>" if value is None else value for value in values)
        verdict.reasons.append(f"{DRY_RUN_FLAG} ({shown}) is not a dry run → no change")
        return
    if not verdict.certain:
        verdict.reasons.append(f"{DRY_RUN_FLAG} ignored: level includes fail closed → no change")
        return
    if verdict.level not in rules.dry_run.applies_to:
        verdict.reasons.append(f"{DRY_RUN_FLAG} doesn't lower {verdict.level} → no change")
        return
    verdict.lower_to(rules.dry_run.lowers_to, f"{DRY_RUN_FLAG}={values[-1]}")


def _match_verb(words: list[str], rules: RuleSet) -> tuple[str, ...] | None:
    """Longest match first (trap 3): `rollout status` must win over a shorter `rollout`."""
    lowered = [word.lower() for word in words]
    for length in range(min(rules.longest_verb, len(lowered)), 0, -1):
        candidate = tuple(lowered[:length])
        if candidate in rules.verb_levels:
            return candidate
    return None
