"""IKBranchRanking — an arm's IK order preference: every closed-form IK branch with an explicit rank 1..N.

A closed-form IK returns every branch (a UR's 8: shoulder x elbow x wrist; a five-bar arm's J1 root x
elbow x wrist family). Which one a planner takes first is a policy of the ARM, not of the solver, so
it is data: one table, each branch id and its rank. MoveIt's IKFast plugins order solutions by
distance to a seed and KDL returns one; neither states a preference you can read or edit. Here the
arm states it, and a viewer edits the numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class IKBranchRanking(Msg):
    """An arm's IK order preference: an explicit rank (1 = preferred) for every IK branch.

    - `axes`: what a branch id's numbers mean, e.g. ``("shoulder", "elbow", "wrist")``.
    - `branches`: every branch id, one int per axis (e.g. ``(1, -1, 1)``), each once.
    - `ranks`: the rank of each branch, the same length: a permutation of 1..N.
    - `labels`: optional words per branch (``"J1 normal · working elbow · wrist +1"``); empty: none.
    - `doc`: why this order (the arm's own reasoning).

    `rank(branch)` / `ordered()` / `with_rank(branch, rank)`. A solver sorts its solutions by
    `rank(solution's branch)`; ties (none in a full ranking) and a per-target secondary key (e.g.
    a wrist angle nearest 0, which depends on the target) are the consumer's, documented there.

    WHY explicit numbers (Zach, 2026-12-02: "the IK order prefer should be a default robot_msg. and I
    think it would be best for clarity is just explicitly rank all of the solutions so in the UR you
    should assign 8 numbers 1 - 8 in the order of preference").
    """

    axes: tuple[str, ...]
    branches: tuple[tuple[int, ...], ...]
    ranks: tuple[int, ...]
    labels: tuple[str, ...] = ()
    doc: str = ""

    def __post_init__(self) -> None:
        axes = tuple(str(a) for a in self.axes)
        if not axes:
            raise ValueError("IKBranchRanking.axes must name at least one axis")
        branches = tuple(tuple(int(v) for v in b) for b in self.branches)
        for b in branches:
            if len(b) != len(axes):
                raise ValueError(f"IKBranchRanking branch {b} has {len(b)} values for {len(axes)} axes {axes}")
        if len(set(branches)) != len(branches):
            raise ValueError("IKBranchRanking.branches must each appear once")
        ranks = tuple(int(r) for r in self.ranks)
        if len(ranks) != len(branches):
            raise ValueError(f"IKBranchRanking needs one rank per branch ({len(branches)}), got {len(ranks)}")
        if sorted(ranks) != list(range(1, len(ranks) + 1)):
            raise ValueError(f"IKBranchRanking.ranks must be a permutation of 1..{len(ranks)}, got {ranks}")
        labels = tuple(str(x) for x in self.labels)
        if labels and len(labels) != len(branches):
            raise ValueError(f"IKBranchRanking.labels must be empty or one per branch ({len(branches)})")
        set_field(self, "axes", axes)
        set_field(self, "branches", branches)
        set_field(self, "ranks", ranks)
        set_field(self, "labels", labels)
        set_field(self, "doc", str(self.doc))

    @classmethod
    def from_order(cls, axes, ordered, *, labels=(), doc: str = "") -> IKBranchRanking:
        """A ranking from branches listed best first (rank 1, 2, ...)."""

        ordered = tuple(tuple(int(v) for v in b) for b in ordered)
        return cls(axes=tuple(axes), branches=ordered, ranks=tuple(range(1, len(ordered) + 1)), labels=tuple(labels), doc=doc)

    def rank(self, branch) -> int:
        """The branch's rank (1 = preferred); a branch the table does not list ranks after every listed one (N + 1)."""

        key = tuple(int(v) for v in branch)
        for b, r in zip(self.branches, self.ranks, strict=True):
            if b == key:
                return r
        return len(self.ranks) + 1

    def label(self, branch) -> str:
        key = tuple(int(v) for v in branch)
        if self.labels:
            for b, words in zip(self.branches, self.labels, strict=True):
                if b == key:
                    return words
        return " · ".join(f"{a} {v:+d}" for a, v in zip(self.axes, key, strict=True))

    def ordered(self) -> tuple[tuple[int, ...], ...]:
        """The branches, best first."""

        return tuple(b for _, b in sorted(zip(self.ranks, self.branches, strict=True)))

    def with_rank(self, branch, rank: int) -> IKBranchRanking:
        """The same table with ``branch`` moved to ``rank``; the others keep their order around it."""

        key = tuple(int(v) for v in branch)
        if key not in self.branches:
            raise ValueError(f"{key} is not one of this ranking's branches")
        order = [b for b in self.ordered() if b != key]
        rank = max(1, min(int(rank), len(self.branches)))
        order.insert(rank - 1, key)
        new_rank = {b: k + 1 for k, b in enumerate(order)}
        return self.replace(ranks=tuple(new_rank[b] for b in self.branches))
