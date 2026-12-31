"""The chat in a terminal (docs/02-architecture.md D97).

    python -m kube_assistant.app.cli [--user NAME] [--debug]
    python -m kube_assistant.app.cli --spend

It reads a line, sends it, and prints the reply. `exit`, Ctrl+C or the end of the input close it. The exit code is 0, or 2
when it can't start, with the reason in one line. It writes no log: what was said is only in the memory and in the trace.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from kube_assistant.app.render import render_debug, render_plain
from kube_assistant.app.session import HELP, NEW_SESSION, AppSession, going_on, load, open_session, send
from kube_assistant.llm import spend_report
from kube_assistant.startup_error import StartupError

ROOT = Path(__file__).resolve().parents[3]
CANT_START = 2                              # as a wrong argument
EXIT = "exit"
GOODBYE = "Goodbye."


def main(arguments: Sequence[str] | None = None, root: Path = ROOT) -> int:
    options = _parser().parse_args(arguments)
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")              # a pipe on Windows has another one
    try:
        if options.spend:
            print(spend_report(root))
            return 0
        app = open_session(load(root), options.user)
        with app.services.store:
            chat(app, debug=options.debug)
    except StartupError as error:
        print(error, file=sys.stderr)
        return CANT_START
    except (KeyboardInterrupt, EOFError):
        print()                             # after the prompt, or the ^C
    print(GOODBYE)
    return 0


def chat(app: AppSession, *, debug: bool) -> None:
    """Until `exit`. Ctrl+C and the end of the input go through, to whoever called."""
    print(f"{HELP} To leave, {EXIT}.")
    while (message := input("\n> ").strip()) != EXIT:
        if not message:
            continue
        result = send(app, message)
        print(f"\n{render_plain(result.reply)}")
        if debug:
            print(f"\n{render_debug(result.trace)}")
        before, app = app, going_on(app)
        if app is not before:
            print(f"\n{NEW_SESSION}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.app.cli", description="Ask about Kubernetes, in the terminal.")
    parser.add_argument("--user", default="local", type=_name, help="whose memory to use (default: %(default)s). It is no login")
    parser.add_argument("--debug", action="store_true", help="after each reply: its trace ID, times, tokens and cost")
    parser.add_argument("--spend", action="store_true", help="show what the project spent on the model, and leave")
    return parser


def _name(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("a name can't be blank")
    return value.strip()


if __name__ == "__main__":
    raise SystemExit(main())
