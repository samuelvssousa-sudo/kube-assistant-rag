"""What was spent, in total and by purpose (D93). It reads the ledger, and calls nobody.

    python -m kube_assistant.llm.spend
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kube_assistant.llm.report import spend_report
from kube_assistant.startup_error import StartupError

ROOT = Path(__file__).resolve().parents[3]


def main(arguments: Sequence[str] | None = None, root: Path = ROOT) -> int:
    argparse.ArgumentParser(prog="python -m kube_assistant.llm.spend", description="What was spent (D93).").parse_args(arguments)
    try:
        print(spend_report(root))
    except StartupError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
