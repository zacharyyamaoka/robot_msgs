"""ComponentSpec — one addressable hardware component: one joint's servo (hwc/1, PEP 0003).

``joint = sign * servo + offset_rad``, exactly `robot_msgs.control.Servo`: a `HardwareDescription` turns its components into
the `JointTable` a `HardwareInterface` maps through, so the description and the table can never disagree on a CAN id.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from robot_msgs._core import FrozenDict
from robot_msgs.control.part_use import PartUse

COMPONENT_KINDS: tuple[str, ...] = ("revolute", "prismatic")
"""revolute: rad, rad/s, N·m. prismatic: m, m/s, N (`robot_msgs.control.component.STATE_UNITS`)."""


@dataclass(frozen=True)
class ComponentSpec:
    """One joint's servo, as the hardware folder records it.

    - `name`: the joint name the `HardwareInterface` uses; `can_id`: the board's id on the description's bus.
    - `sign` (+1 / -1) and `offset_rad`: the encoder's sign and zero, ``joint = sign * servo + offset_rad``.
    - `kind`: ``"revolute"`` or ``"prismatic"`` (which units its state rows carry); `frame`: the joint frame in the robot
      description (``""`` = `name`).
    - `parts`: the robotparts parts it is built from (`PartUse`); `gear_ratio`: a design reduction that is NOT a gearbox
      part (a cable drive), else 1.0, `sources` saying which.
    - `position_range`: (low, high) from the description or the hard stops, None when unknown; `home`: the home position.
    - `identity`: the board identity expected (``uuid_prefix``, ``firmware``); `sources`: field -> where its value came from.
    """

    name: str
    can_id: int
    sign: int = 1
    offset_rad: float = 0.0
    kind: str = "revolute"
    frame: str = ""
    parts: tuple[PartUse, ...] = ()
    gear_ratio: float = 1.0
    position_range: tuple[float, float] | None = None
    home: float = 0.0
    identity: Mapping[str, str] = field(default_factory=FrozenDict)
    sources: Mapping[str, str] = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"ComponentSpec.name must be a non-empty joint name, got {self.name!r}")
        if isinstance(self.can_id, bool) or int(self.can_id) != self.can_id or int(self.can_id) < 0:
            raise ValueError(f"ComponentSpec {self.name!r}: can_id must be a non-negative integer, got {self.can_id!r}")
        _set(self, "can_id", int(self.can_id))
        if self.sign not in (1, -1) or isinstance(self.sign, bool):
            raise ValueError(f"ComponentSpec {self.name!r}: sign is +1 or -1, got {self.sign!r}")
        _set(self, "sign", int(self.sign))
        if self.kind not in COMPONENT_KINDS:
            raise ValueError(f"ComponentSpec {self.name!r}: kind {self.kind!r} is not one of {COMPONENT_KINDS}")
        for name in ("offset_rad", "gear_ratio", "home"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"ComponentSpec {self.name!r}: {name} must be finite, got {value!r}")
            _set(self, name, value)
        if self.gear_ratio <= 0.0:
            raise ValueError(f"ComponentSpec {self.name!r}: gear_ratio must be > 0, got {self.gear_ratio!r}")
        _set(self, "frame", str(self.frame))
        parts = tuple(self.parts)
        for part in parts:
            if not isinstance(part, PartUse):
                raise TypeError(f"ComponentSpec {self.name!r}: parts must be PartUse, got {type(part).__name__}")
        _set(self, "parts", parts)
        if self.position_range is not None:
            low, high = (float(v) for v in self.position_range)
            if not low <= high:
                raise ValueError(f"ComponentSpec {self.name!r}: position_range low {low} > high {high}")
            _set(self, "position_range", (low, high))
        _set(self, "identity", FrozenDict((str(k), str(v)) for k, v in dict(self.identity).items()))
        _set(self, "sources", FrozenDict((str(k), str(v)) for k, v in dict(self.sources).items()))

    @property
    def joint_frame(self) -> str:
        """`frame`, or `name` when the frame is unset."""
        return self.frame or self.name


def _set(spec: object, name: str, value: object) -> None:
    object.__setattr__(spec, name, value)


__all__ = ["COMPONENT_KINDS", "ComponentSpec"]
