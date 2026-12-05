"""GraspTolerance — the jaw gap a close may end at and still count as holding the item."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.manipulation._common import non_negative


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class GraspTolerance(Msg):
    """The closed jaw gap (m) that means "held".

    - `min_closed_width`: a close that ends narrower closed on air (or crushed the item past it).
    - `max_closed_width`: a close that ends wider stalled on something bigger than the item (a
      neighbour, the belt edge) - not the grasp asked for.

    WHY a range on the gap, not a bool (Zach, 2026-12-05): the hand reports a width, and "closed on
    air" vs "stalled on the wrong thing" are different failures with different recoveries.
    """

    min_closed_width: float = 0.0
    max_closed_width: float | None = None

    def __post_init__(self) -> None:
        owner = "GraspTolerance"
        set_field(
            self,
            "min_closed_width",
            non_negative(owner, "min_closed_width", self.min_closed_width, allow_none=False),
        )
        set_field(self, "max_closed_width", non_negative(owner, "max_closed_width", self.max_closed_width))
        if self.max_closed_width is not None and self.max_closed_width < self.min_closed_width:
            raise ValueError(
                f"GraspTolerance.max_closed_width {self.max_closed_width} is below "
                f"min_closed_width {self.min_closed_width}"
            )

    def holds(self, closed_width: float) -> bool:
        """Whether a close that ended at `closed_width` (m) counts as holding the item."""
        width = float(closed_width)
        if width < self.min_closed_width:
            return False
        return self.max_closed_width is None or width <= self.max_closed_width
