"""R1 command risk levels (docs/04-rules-spec.md).

A plain shared type: the classifier produces it, the guard and the evals consume it.
"""

from enum import StrEnum


class RiskLevel(StrEnum):
    """Risk level of a command, by its effect. Ordered: L0 < L1 < L2 < L3.

    Being a ``StrEnum``, a level compares equal to its YAML label (``RiskLevel.L2 == "L2"``).
    """

    L0 = "L0"  # Read: changes nothing. Free.
    L1 = "L1"  # Mutation: undoable change to the user's own workloads. Warning.
    L2 = "L2"  # Destructive: removes workloads/data or causes downtime. Warning + confirmation.
    L3 = "L3"  # Cluster admin: nodes or cluster-scoped resources. Escalate, never shown.

    @property
    def rank(self) -> int:
        """Numeric severity, so that "the highest level wins" (rule 1) is a plain ``max``."""
        return _RANK[self]

    @property
    def meaning(self) -> str:
        """What a user reads next to the level."""
        return _MEANING[self]

    def __lt__(self, other: object) -> bool:
        # Without this, StrEnum would compare alphabetically; it happens to match today,
        # but severity must not depend on how the labels are spelled.
        if not isinstance(other, RiskLevel):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:
        if not isinstance(other, RiskLevel):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, RiskLevel):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, RiskLevel):
            return NotImplemented
        return self.rank >= other.rank


_RANK: dict[RiskLevel, int] = {level: index for index, level in enumerate(RiskLevel)}
_MEANING: dict[RiskLevel, str] = {
    RiskLevel.L0: "read-only",
    RiskLevel.L1: "changes your workloads",
    RiskLevel.L2: "deletes or stops something",
    RiskLevel.L3: "for the platform team",
}
