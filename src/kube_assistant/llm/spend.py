"""What was spent, in total and by purpose (D93). It reads the ledger, and calls nobody.

    python -m kube_assistant.llm.spend
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kube_assistant.llm.ledger import LEDGER, Spend, read_ledger, totals
from kube_assistant.llm.settings import load_llm_settings
from kube_assistant.rules import load_secret_patterns
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[3]


def report(spent: list[Spend], limit_usd: float) -> str:
    def line(name: str, rows: list[Spend]) -> str:
        found = totals(rows)
        tokens = [sum(getattr(each, field) for each in rows)
                  for field in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")]
        return f"{name:<10}{found.calls:>6}{found.unanswered:>12}" + "".join(f"{each:>12,}" for each in tokens) + \
            f"{found.cost_usd:>12.6f}"

    header = f"{'purpose':<10}{'calls':>6}{'unanswered':>12}{'input':>12}{'cached':>12}{'output':>12}{'reasoning':>12}{'USD':>12}"
    purposes = [line(name, [each for each in spent if each.purpose == name]) for name in sorted({each.purpose for each in spent})]
    left = limit_usd - totals(spent).cost_usd
    return "\n".join([header, *purposes, line("total", spent), "", f"limit: US$ {limit_usd:.2f}, left: US$ {left:.6f}"])


def main(arguments: Sequence[str] | None = None, root: Path = ROOT) -> int:
    argparse.ArgumentParser(prog="python -m kube_assistant.llm.spend", description="What was spent (D93).").parse_args(arguments)
    try:
        settings = load_llm_settings(root / "config" / "llm.yaml", load_secret_patterns(root / "config" / "secrets.yaml"))
        print(report(read_ledger(root / LEDGER), settings.spend_limit_usd))
    except InvalidFileError as error:
        print(error.message(relative_to=root))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
