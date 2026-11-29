"""A perception snapshot in the frame a skill plans in."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.behavior.bt_state import _frozen_json


@dataclass(frozen=True, eq=False, repr=False)
class Sighting(Msg):
    """Item and named refusal records from one look, in their observed order.

    Item records retain the adapter's geometry and item IDs. The arm-base centres
    supplied by a belt look are named `centre_arm_base_m`. The ordered refusal
    records can include repeated `name` codes for different targets. `stamp` is in
    seconds and `base_frame` identifies the frame of the planning geometry.
    """

    # WHY object: a look can contain literal keys such as "dtype" or "_type",
    # which the Msg decoder would interpret as array or message tags under Any.
    items: tuple[Mapping[str, object], ...]
    base_frame: str
    stamp: float
    refusals: tuple[Mapping[str, object], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.base_frame, str) or not self.base_frame:
            raise ValueError("Sighting.base_frame must be a non-empty string")
        stamp = float(self.stamp)
        if not math.isfinite(stamp):
            raise ValueError("Sighting.stamp must be finite")
        set_field(self, "stamp", stamp)
        for field in ("items", "refusals"):
            rows = tuple(getattr(self, field))
            if any(not isinstance(row, Mapping) for row in rows):
                raise TypeError(f"Sighting.{field} must contain mappings")
            set_field(self, field, _frozen_json(rows, f"Sighting.{field}"))
