"""Shell and kubectl syntax: tokens, flags and positional arguments. No risk policy lives here.

Everything that can't be parsed with confidence raises :class:`UnparseableCommand`. The classifier
turns that exception into the default level (fail closed, R1 rule 3), so a parser gap can only
make a command *stricter*, never milder.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, replace


class UnparseableCommand(ValueError):
    """The command can't be read with confidence. The message says why (it goes to the trace)."""


# --- kubectl flag grammar ----------------------------------------------------------------------
#
# A flag written `--name value` consumes the next word only if it takes a value. Guessing wrong
# shifts every later argument, so arity is listed explicitly. A flag in neither set has an
# *unknown* arity: before the verb that makes the verb impossible to locate (unparseable); after
# the verb the next word is kept as an *ambiguous* positional (see `Positional`).

# Global flags, the only ones kubectl accepts before the verb.
GLOBAL_VALUE_FLAGS = frozenset({
    "-n", "--namespace", "--context", "--cluster", "--user", "--kubeconfig",
    "-s", "--server", "--token", "--as", "--as-group", "--as-uid", "--request-timeout",
    "--certificate-authority", "--client-certificate", "--client-key", "--tls-server-name",
    "--cache-dir", "-v", "--v", "--vmodule", "--log-file", "--profile", "--profile-output",
})
GLOBAL_BOOLEAN_FLAGS = frozenset({
    "--insecure-skip-tls-verify", "--match-server-version", "--warnings-as-errors",
    "--disable-compression",
})

# Command flags (after the verb). Flags whose arity depends on the verb are deliberately in
# neither set: `-f` is `--filename` (value) for apply/delete but `--follow` (boolean) for logs,
# and `-p` is `--patch` (value) for patch but `--previous` (boolean) for logs. Unknown arity is
# handled safely by the ambiguous-positional mechanism.
COMMAND_VALUE_FLAGS = GLOBAL_VALUE_FLAGS | frozenset({
    "-l", "--selector", "-o", "--output", "-c", "--container", "--filename", "--patch",
    "--field-selector", "--replicas", "--grace-period", "--timeout", "--type", "--sort-by",
    "--since", "--since-time", "--tail", "--image", "-L", "--label-columns", "--template",
    "--current-replicas", "--resource-version", "--pod-running-timeout", "--field-manager",
    "--clusterrole", "--role", "--verb", "--resource", "--duration",
})
# `--dry-run` and `--cascade` have an optional value: kubectl reads `--dry-run client` as a bare
# `--dry-run` followed by the positional `client`. Treating them as boolean matches kubectl.
COMMAND_BOOLEAN_FLAGS = GLOBAL_BOOLEAN_FLAGS | frozenset({
    "-A", "--all-namespaces", "--all", "--force", "--prune", "--overwrite", "--recursive", "-R",
    "-i", "--stdin", "-t", "--tty", "-it", "-ti", "-q", "--quiet", "-w", "--watch",
    "--show-labels", "--wait", "--ignore-daemonsets", "--delete-emptydir-data",
    "--all-containers", "--previous", "--follow", "--dry-run", "--cascade", "--now",
    "--no-headers", "--record", "--local", "--server-side", "--force-conflicts", "--validate",
})


@dataclass(frozen=True)
class Flag:
    """One flag occurrence. ``value`` is None when the flag was written without a value."""

    name: str
    value: str | None


@dataclass(frozen=True)
class Positional:
    """A non-flag argument.

    ``ambiguous`` is True when the word directly follows a flag of unknown arity, so it may be
    that flag's value rather than a real argument. Callers that look for the resource type must
    consider it as a candidate *and* keep looking (see `parse_arguments`).
    """

    text: str
    ambiguous: bool = False


@dataclass(frozen=True)
class ParsedArguments:
    flags: tuple[Flag, ...]
    positionals: tuple[Positional, ...]
    tail: tuple[str, ...] | None  # words after a bare `--`, or None if there is no `--`


# --- tokenization -----------------------------------------------------------------------------

# Characters shlex returns as separate punctuation tokens. Newline is one of them on purpose: as
# whitespace it would glue `kubectl get pods` and the next line's `kubectl delete ns x` into a
# single, apparently harmless command.
_PUNCTUATION = "();<>|&\n"
_LINE_CONTINUATION = re.compile(r"\\\r?\n")

# Decision D5: `<pod-name>` is a placeholder written by the assistant, not a redirection.
# Only a single word starting with a letter qualifies; `< file`, `<pod name>` stay shell syntax.
PLACEHOLDER = re.compile(r"<[A-Za-z][A-Za-z0-9_.-]*>")
# Before tokenizing, the angle brackets of a placeholder are swapped for private-use characters,
# which shlex treats as ordinary word characters (inside or outside quotes), and swapped back
# afterwards. Without this, shlex would split `<pod>` into the operators `<` and `>`.
_OPEN, _CLOSE = "\ue000", "\ue001"

# Decision D6: output thrown away (`2>/dev/null`, `>/dev/null`, `&>/dev/null`) or merged
# (`2>&1`) writes nothing, so it is removed before tokenizing instead of counting as a
# redirection. It must be a whole shell word: `>/dev/nullx` and `2>/dev/sda` stay redirections.
_WORD_START = r"(?<![^\s;|&])"          # start of text, or after whitespace or an operator
_WORD_END = r"(?![^\s;|&)])"            # end of text, or before whitespace or an operator
_DISCARDED_OUTPUT = re.compile(
    rf"{_WORD_START}(?:[12]?>>?|&>>?)\s*/dev/null{_WORD_END}|{_WORD_START}[12]>&[12]{_WORD_END}"
)


def tokenize(command: str) -> list[str]:
    """Split a command line into shell words and operator tokens, respecting quotes.

    Placeholders (`<pod-name>`) come out as single words. Raises UnparseableCommand on
    unbalanced quotes or a trailing escape.
    """
    text = _LINE_CONTINUATION.sub(" ", command)
    text = _DISCARDED_OUTPUT.sub(" ", text)
    text = PLACEHOLDER.sub(lambda match: f"{_OPEN}{match.group()[1:-1]}{_CLOSE}", text)
    lexer = shlex.shlex(text, posix=True, punctuation_chars=_PUNCTUATION)
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError as error:  # e.g. "No closing quotation"
        raise UnparseableCommand(f"tokenization failed: {error}") from error
    return [token.replace(_OPEN, "<").replace(_CLOSE, ">") for token in tokens]


def is_opaque(word: str) -> bool:
    """A word whose real value is unknown: a shell variable (`$KIND`) or a placeholder (D5)."""
    return "$" in word or PLACEHOLDER.fullmatch(word) is not None


def is_flag(word: str) -> bool:
    """A flag starts with `-`. A lone `-` (stdin) and `--` (end of flags) are not flags."""
    return word.startswith("-") and word not in ("-", "--")


def split_flag(word: str) -> tuple[str, str | None]:
    """`--name=value` → (`--name`, `value`); `--name` → (`--name`, None)."""
    name, separator, value = word.partition("=")
    return name, (value if separator else None)


# --- command chains ---------------------------------------------------------------------------

# Operators that separate independent commands: `|`, `||`, `&&`, `;`, `&` and newlines. Each side
# is classified on its own and the highest level wins.
_SEPARATOR_CHARS = frozenset("|&;\n")
_PUNCTUATION_CHARS = frozenset(_PUNCTUATION)


@dataclass(frozen=True)
class Segment:
    """One simple command of a chain.

    ``unsupported`` lists shell syntax the classifier doesn't model (redirections, subshells,
    command substitution). The words are still classified, so a visible L3 stays L3, but the
    segment can't be lower than the default level.
    """

    words: tuple[str, ...]
    unsupported: tuple[str, ...] = ()
    # True when the operator right before this command is a plain pipe `|` (decision D6).
    after_pipe: bool = False

    @property
    def text(self) -> str:
        return " ".join(self.words)


_NEEDS_A_COMMAND_AFTER = frozenset({"|", "|&", "||", "&&"})      # `;` and `&` can end a line


def split_segments(tokens: list[str]) -> list[Segment]:
    """Split tokens on command separators. Empty segments (`a ;; b`, a trailing `;`) are dropped.

    A chain that ends in `|`, `||` or `&&` lacks a command, so its last segment is not fully read (decision D73).

    Limitation: shlex removes quotes, so a quoted `"&&"` argument looks like an operator. That
    only splits a command more than needed; each part is still classified, and fails closed if
    it isn't a command.
    """
    segments: list[Segment] = []
    words: list[str] = []
    unsupported: list[str] = []
    after_pipe = False
    open_operator = ""

    def flush() -> None:
        if words or unsupported:
            segments.append(Segment(tuple(words), tuple(unsupported), after_pipe))
        words.clear()
        unsupported.clear()

    for token in tokens:
        is_punctuation = bool(token) and set(token) <= _PUNCTUATION_CHARS
        if is_punctuation and set(token) <= _SEPARATOR_CHARS:
            flush()
            # A pipe may be followed by a line break (`cmd |⏎ grep x`); `||` is not a pipe.
            after_pipe = token.strip("\n") == "|"
            if operator := token.strip("\n"):               # a line break after it doesn't close the chain
                open_operator = operator if operator in _NEEDS_A_COMMAND_AFTER else ""
        elif is_punctuation:
            unsupported.append(f"shell syntax {token!r}")  # `>`, `<`, `(`, `)`, ...
        else:
            if "`" in token or "$(" in token:
                unsupported.append("command substitution")
            words.append(token)
            open_operator = ""
    flush()
    if open_operator and segments:
        last = segments[-1]
        segments[-1] = replace(last, unsupported=(*last.unsupported, f"nothing after {open_operator!r}"))
    return segments


# --- options of pipe filters ------------------------------------------------------------------

def find_forbidden_option(arguments: list[str] | tuple[str, ...], forbidden: tuple[str, ...]) -> str | None:
    """The first argument that uses a forbidden option of a filter (D6), or None.

    Every spelling counts, erring on the side of a match (a false match only makes the command
    fail closed): `-o file`, `-ofile`, grouped `-ro`, `--output=file`, and GNU abbreviations of
    long options (`--out`). Arguments after `--` are operands, not options.
    """
    short_letters = {option[1] for option in forbidden if not option.startswith("--")}
    long_names = [option[2:] for option in forbidden if option.startswith("--")]
    for word in arguments:
        if word == "--":
            break
        if word.startswith("--"):
            name = word[2:].partition("=")[0]
            if name and any(long_name.startswith(name) for long_name in long_names):
                return word
        elif word.startswith("-") and len(word) > 1:
            # A group of short options, possibly with an attached value: `-ro`, `-ofile`.
            if any(letter in short_letters for letter in word[1:]):
                return word
    return None


# --- options of wrapper programs --------------------------------------------------------------

@dataclass(frozen=True)
class ProgramOptions:
    """Option grammar of a wrapper program, enough to find where its inner command starts."""

    value_options: frozenset[str]    # consume the next word (or an attached value: `-n1`)
    boolean_options: frozenset[str]
    numeric_option: bool = False     # accepts `-10` as an option (`nice -10 cmd`)
    # Options whose value is itself a command, split into words (`env -S "kubectl drain x"`).
    split_string_options: frozenset[str] = frozenset()


XARGS_OPTIONS = ProgramOptions(
    value_options=frozenset({
        "-I", "-L", "-n", "-P", "-d", "-E", "-s", "-a", "--max-args", "--max-procs",
        "--delimiter", "--arg-file", "--max-lines", "--max-chars", "--replace", "--eof",
    }),
    boolean_options=frozenset({
        "-0", "--null", "-r", "--no-run-if-empty", "-t", "--verbose", "-p", "--interactive",
        "-x", "--exit", "-o", "--open-tty",
    }),
)
WATCH_OPTIONS = ProgramOptions(
    value_options=frozenset({"-n", "--interval"}),
    boolean_options=frozenset({
        "-d", "--differences", "-t", "--no-title", "-b", "--beep", "-e", "--errexit",
        "-g", "--chgexit", "-c", "--color", "-x", "--exec", "-p", "--precise", "-w", "--no-wrap",
    }),
)


# Transparent prefixes: programs that run the rest of their arguments as a command without
# changing what it does to the cluster. rules.yaml lists which ones are enabled; a prefix is
# accepted there only if its option grammar is defined here.
PREFIX_OPTIONS: dict[str, ProgramOptions] = {
    "sudo": ProgramOptions(
        value_options=frozenset({
            "-u", "--user", "-g", "--group", "-C", "--close-from", "-p", "--prompt", "-r",
            "--role", "-t", "--type", "-U", "--other-user", "-D", "--chdir", "-R", "--chroot",
            "-T", "--command-timeout", "-h", "--host",
        }),
        boolean_options=frozenset({
            "-E", "--preserve-env", "-H", "--set-home", "-n", "--non-interactive", "-k",
            "--reset-timestamp", "-K", "-S", "--stdin", "-b", "--background", "-i", "--login",
            "-s", "--shell", "-P", "--preserve-groups", "-A", "--askpass", "-B", "--bell",
        }),
    ),
    # `env -S "<cmd>"` turns its value into the command: it is split and classified, and the
    # caller adds the fail-closed floor (see skip_program_options).
    "env": ProgramOptions(
        value_options=frozenset({"-u", "--unset", "-C", "--chdir"}),
        boolean_options=frozenset({"-", "-i", "--ignore-environment", "-0", "--null", "-v", "--debug"}),
        split_string_options=frozenset({"-S", "--split-string"}),
    ),
    "time": ProgramOptions(
        value_options=frozenset({"-o", "--output", "-f", "--format"}),
        boolean_options=frozenset({"-p", "--portability", "-v", "--verbose", "-a", "--append", "-q", "--quiet"}),
    ),
    "nice": ProgramOptions(
        value_options=frozenset({"-n", "--adjustment"}),
        boolean_options=frozenset(),
        numeric_option=True,
    ),
}

# Words that open or continue a compound command (`for x in a; do kubectl delete ns $x; done`). The
# command after one still runs, so it is read; the keyword itself puts a floor (D32).
SHELL_KEYWORDS = frozenset({"do", "then", "else", "elif", "if", "while", "until", "!", "{"})
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_NUMERIC_OPTION = re.compile(r"--?\d+")
KUBECTL = "kubectl"


def is_assignment(word: str) -> bool:
    """`KUBECONFIG=~/.kube/prod`: a variable assignment in front of a command."""
    return _ASSIGNMENT.match(word) is not None


def is_kubectl_program(word: str, aliases: frozenset[str] | tuple[str, ...] = ()) -> bool:
    """`kubectl`, any path to it (`/usr/local/bin/kubectl`, `./kubectl`), or a listed alias (`k`).

    Aliases are matched as bare names only: an alias is a shell name, not a file.
    """
    return word == KUBECTL or word.endswith(f"/{KUBECTL}") or word in aliases


def skip_program_options(
    words: list[str], options: ProgramOptions
) -> tuple[list[str], str | None]:
    """Return the inner command after a program's own options, and a fail-closed issue or None.

    ``words`` excludes the program name. Raises UnparseableCommand on an unknown option, because
    then the start of the inner command can't be located with confidence.

    A split-string option (`env -S "<cmd>"`) holds the command itself: its value is split into
    words like a shell would, followed by the remaining arguments. The splitting rules of the real
    program differ in details, so the issue returned asks the caller for the fail-closed floor.
    """
    index = 0
    while index < len(words) and words[index].startswith("-"):
        word = words[index]
        name, value = split_flag(word)
        if word == "--":
            return words[index + 1:], None
        split_string = _split_string_value(words, index, options)
        if split_string is not None:
            option, value_text, next_index = split_string
            try:
                inner = shlex.split(value_text)
            except ValueError as error:
                raise UnparseableCommand(f"{option} value can't be split: {error}") from error
            issue = f"{option} turns its value into a command (splitting not modeled exactly)"
            return inner + words[next_index:], issue
        if value is not None or name in options.boolean_options:
            index += 1
        elif name in options.value_options:
            index += 2
        elif _has_attached_short_value(word, options):
            index += 1
        elif options.numeric_option and _NUMERIC_OPTION.fullmatch(word):
            index += 1
        else:
            raise UnparseableCommand(f"unknown option {word!r}; can't locate the inner command")
    return words[index:], None


def _split_string_value(
    words: list[str], index: int, options: ProgramOptions
) -> tuple[str, str, int] | None:
    """If ``words[index]`` is a split-string option, return (option, value, index after it).

    Spellings: `-S value`, `-Svalue`, `--split-string=value`, `--split-string value`. A missing
    value is unparseable.
    """
    word = words[index]
    name, value = split_flag(word)
    if name in options.split_string_options:
        if value is not None:
            return name, value, index + 1
        if index + 1 >= len(words):
            raise UnparseableCommand(f"{name} without a value")
        return name, words[index + 1], index + 2
    for option in options.split_string_options:
        is_short = len(option) == 2 and not option.startswith("--")
        if is_short and word.startswith(option) and len(word) > 2:
            return option, word[2:], index + 1
    return None


def _has_attached_short_value(word: str, options: ProgramOptions) -> bool:
    """`-n1`, `-I{}`: a short value option with its value in the same word."""
    return len(word) > 2 and not word.startswith("--") and word[:2] in options.value_options


# --- kubectl command structure ----------------------------------------------------------------

class UnknownGlobalFlag(UnparseableCommand):
    """A flag of unknown arity before the verb: the verb is either right after it or one later.

    ``index`` is the flag's position in the words given to `skip_global_flags`, so a caller can
    build both readings instead of giving up on the whole command.
    """

    def __init__(self, name: str, index: int) -> None:
        super().__init__(f"unknown flag {name} before the verb; can't locate the verb")
        self.name = name
        self.index = index


def skip_global_flags(words: list[str]) -> tuple[tuple[Flag, ...], int]:
    """Consume the global flags between `kubectl` and the verb (trap 2: `kubectl -n shop delete`).

    ``words`` excludes `kubectl` itself. Returns the flags and the index where the verb starts.
    Raises UnknownGlobalFlag on a flag whose arity is unknown (written without `=`), because
    then the verb can't be located with confidence.
    """
    flags: list[Flag] = []
    index = 0
    while index < len(words) and is_flag(words[index]):
        name, value = split_flag(words[index])
        if value is None and name in GLOBAL_VALUE_FLAGS:
            if index + 1 >= len(words):
                raise UnparseableCommand(f"global flag {name} has no value")
            value = words[index + 1]
            index += 1
        elif value is None and name not in GLOBAL_BOOLEAN_FLAGS:
            raise UnknownGlobalFlag(name, index)
        flags.append(Flag(name, value))
        index += 1
    return tuple(flags), index


def parse_arguments(words: list[str]) -> ParsedArguments:
    """Split the words after the verb into flags, positionals and the `--` tail.

    Arity rules, per flag:
    * `--name=value`: self-contained;
    * known value flag: consumes the next word as its value;
    * known boolean flag: consumes nothing;
    * unknown: consumes nothing, and the next word is marked ambiguous.
    """
    flags: list[Flag] = []
    positionals: list[Positional] = []
    next_is_ambiguous = False
    index = 0
    while index < len(words):
        word = words[index]
        if word == "--":
            return ParsedArguments(tuple(flags), tuple(positionals), tuple(words[index + 1:]))
        if is_flag(word):
            name, value = split_flag(word)
            if value is None and name in COMMAND_VALUE_FLAGS:
                if index + 1 < len(words):
                    value = words[index + 1]
                    index += 1
                next_is_ambiguous = False
            else:
                next_is_ambiguous = value is None and name not in COMMAND_BOOLEAN_FLAGS
            flags.append(Flag(name, value))
        else:
            positionals.append(Positional(word, ambiguous=next_is_ambiguous))
            next_is_ambiguous = False
        index += 1
    return ParsedArguments(tuple(flags), tuple(positionals), None)
