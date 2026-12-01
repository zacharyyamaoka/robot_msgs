"""Region — a ball in a named frame, for "events near here"."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import finite, name


@dataclass(frozen=True, eq=False, repr=False)
class Region(Msg):
    """Everything within `radius_m` (m, >= 0) of `center` (x, y, z in m) in `frame`.

    WHY a type: fleet_pool hard-coded ``near=(x, y, r)`` over event labels named x and y; the frame was implicit.
    A point is matched from an event's `values` ``x``, ``y`` (and ``z`` when present).
    """

    frame: str
    center: tuple[float, float, float]
    radius_m: float

    def __post_init__(self) -> None:
        set_field(self, "frame", name("Region", "frame", self.frame))
        center = tuple(self.center)
        if len(center) != 3:
            raise ValueError(f"Region.center must be (x, y, z), got {self.center!r}")
        set_field(self, "center", tuple(finite("Region", "center", c) for c in center))
        radius = finite("Region", "radius_m", self.radius_m)
        if radius < 0.0:
            raise ValueError(f"Region.radius_m must be >= 0, got {radius}")
        set_field(self, "radius_m", radius)

    def contains(self, point: Sequence[float]) -> bool:
        """True when `point` (x, y) or (x, y, z), in this frame, is inside; a 2-D point is checked in the plane."""
        coords = tuple(float(c) for c in point)
        if len(coords) not in (2, 3):
            raise ValueError(f"Region.contains needs (x, y) or (x, y, z), got {point!r}")
        return math.dist(coords, self.center[: len(coords)]) <= self.radius_m
