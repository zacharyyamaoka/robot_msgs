"""PathTolerance — how far a waypoint's segment may stray along the way, and on arrival."""

from __future__ import annotations

import math
from dataclasses import dataclass

from robot_msgs._core import Msg, set_field


def _tolerance(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"PathTolerance.{name} must be a finite number >= 0, got {value!r}")
    return value


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class PathTolerance(Msg):
    """Per-joint ``|reference - measured|`` limits (rad or m) on the segment ending at a waypoint.

    - `path_tol`: holds at every sample along the segment; `None` = not checked.
    - `goal_tol`: holds once the waypoint is reached (the segment's last sample); `None` = the
      `path_tol` there too.

    Ported from bam_msgs `PathTolerance(goal_tol, path_tol)`, read by bam_traj_gen's TrajError
    (``thresholds`` is its rule). The whole-run check against a measured trajectory is
    `robot_msgs.compare.Tolerances` (JTC's path / goal tolerances); this is the per-waypoint
    request that feeds it.
    """

    path_tol: float | None = None
    goal_tol: float | None = None

    def __post_init__(self) -> None:
        set_field(self, "path_tol", _tolerance("path_tol", self.path_tol))
        set_field(self, "goal_tol", _tolerance("goal_tol", self.goal_tol))

    def thresholds(self, samples: int) -> list[float | None]:
        """One limit per sample of a segment: `path_tol` along it, `goal_tol` (if set) on the last."""
        limits: list[float | None] = [self.path_tol] * int(samples)
        if limits and self.goal_tol is not None:
            limits[-1] = self.goal_tol
        return limits
