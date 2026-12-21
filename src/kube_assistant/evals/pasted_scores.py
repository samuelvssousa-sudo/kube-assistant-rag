"""How well the pasted-content detection does on labeled cases: block by block (D38)."""

from __future__ import annotations

from collections.abc import Iterable

from kube_assistant.evals.milestones import CountedRate
from kube_assistant.evals.pasted_cases import PastedCase, PastedTag
from kube_assistant.rules.pasted import find_pasted
from kube_assistant.strict_model import StrictModel


class PastedScores(StrictModel):
    """A block counts only with its exact kind, start and end."""

    recall: CountedRate                     # labeled blocks that were found, the known limits included
    precision: CountedRate                  # found blocks that are labeled
    negatives: CountedRate                  # typed messages where nothing was found
    wrong_cases: tuple[str, ...]


def score(cases: Iterable[PastedCase]) -> PastedScores:
    results = [(case, set(case.spans), set(find_pasted(case.text))) for case in cases]
    hits = sum(len(expected & found) for _, expected, found in results)
    typed = [found for case, _, found in results if PastedTag.NEGATIVE in case.tags]
    return PastedScores(
        recall=CountedRate(count=hits, of=sum(len(expected) for _, expected, _ in results)),
        precision=CountedRate(count=hits, of=sum(len(found) for _, _, found in results)),
        negatives=CountedRate(count=sum(not found for found in typed), of=len(typed)),
        wrong_cases=tuple(case.id for case, expected, found in results if expected != found),
    )
