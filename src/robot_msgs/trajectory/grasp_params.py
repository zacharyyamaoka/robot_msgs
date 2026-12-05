"""GraspParams — what a hand needs to know about the item it closes on."""

from __future__ import annotations

from dataclasses import dataclass, field

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.manipulation._common import non_negative, positive
from robot_msgs.trajectory.grasp_tolerance import GraspTolerance

#: the interim open rule (Zach, 2026-12-05): open to the item's width plus this, never the hand's full span
OPEN_MARGIN_M = 0.015


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class GraspParams(Msg):
    """The grasp a `HandParams` closes: the item's size, how wide to open, how hard to squeeze.

    - `object_width` (m): the item across the jaws, as perception measured it.
    - `grasp_width` (m): the jaw gap to open to before the close; never narrower than the item.
      `None` = the interim rule, `object_width + OPEN_MARGIN_M` (`open_width`). WHY an interim rule
      (Zach, 2026-12-05): "open width = item width + 15 mm, not 70 mm. It's ultimately the grasp
      algorithm's job".
    - `close_width` (m): the gap the close is commanded to (0 = shut; the effort cap stops the jaws
      on the item).
    - `max_effort` (N): the jaws' force cap while closing; `None` = the hand's default.
    - `tol`: `GraspTolerance`, the closed gap that counts as held.
    - `object_id`: what is grasped (a detection id), `""` when unknown.
    - `approach_angle` (0..1): how the approach and retreat offsets lean. 0 = completely along the
      grasp's z axis; 1 = completely vertical to gravity / the table surface; between blends the
      two. Ported from bam_msgs ArmParams.vertical_angle_scale (Zach, 2026-12-05: name it
      approach_angle, keep that meaning).
    """

    object_width: float
    grasp_width: float | None = None
    close_width: float = 0.0
    max_effort: float | None = None
    tol: GraspTolerance = field(default_factory=GraspTolerance)
    object_id: str = ""
    approach_angle: float = 0.0

    def __post_init__(self) -> None:
        owner = "GraspParams"
        set_field(self, "object_width", non_negative(owner, "object_width", self.object_width, allow_none=False))
        if self.grasp_width is not None:
            grasp = positive(owner, "grasp_width", self.grasp_width)
            if grasp < self.object_width:
                raise ValueError(
                    f"GraspParams.grasp_width {grasp} is narrower than object_width {self.object_width}"
                )
            set_field(self, "grasp_width", grasp)
        set_field(self, "close_width", non_negative(owner, "close_width", self.close_width, allow_none=False))
        if self.close_width > self.object_width:
            raise ValueError(
                f"GraspParams.close_width {self.close_width} is wider than object_width {self.object_width}"
            )
        if self.max_effort is not None:
            set_field(self, "max_effort", positive(owner, "max_effort", self.max_effort))
        expect_type(f"{owner}.tol", self.tol, GraspTolerance)
        set_field(self, "object_id", str(self.object_id))
        angle = float(self.approach_angle)
        if not 0.0 <= angle <= 1.0:  # WHY this form: NaN fails it too
            raise ValueError(
                f"GraspParams.approach_angle must be in [0, 1] (0 = along grasp z, 1 = vertical), "
                f"got {self.approach_angle!r}"
            )
        set_field(self, "approach_angle", angle)

    @property
    def open_width(self) -> float:
        """The gap to open to: `grasp_width`, else the interim rule `object_width + OPEN_MARGIN_M`."""
        return self.grasp_width if self.grasp_width is not None else self.object_width + OPEN_MARGIN_M

    @classmethod
    def for_item(cls, object_width: float, *, margin: float = OPEN_MARGIN_M, **fields) -> GraspParams:
        """The interim rule spelled out: open to the item plus `margin`, held while the closed gap is
        between a quarter of the item and the item plus that margin."""
        width = float(object_width)
        tol = fields.pop("tol", GraspTolerance(min_closed_width=0.25 * width, max_closed_width=width + margin))
        return cls(object_width=width, grasp_width=width + margin, tol=tol, **fields)
