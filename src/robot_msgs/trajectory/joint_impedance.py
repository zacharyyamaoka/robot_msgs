"""JointImpedance — per-joint stiffness and damping scales on the segment ending at a waypoint."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from robot_msgs._core import Msg, set_field


def _scales(name: str, value: Any) -> tuple[float, ...]:
    scales = tuple(float(s) for s in value)
    if not all(math.isfinite(s) and s >= 0.0 for s in scales):
        raise ValueError(f"JointImpedance.{name} must be finite numbers >= 0, got {value!r}")
    return scales


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class JointImpedance(Msg):
    """Scales on the joint controller's PD gains, one per arm joint (`arm_joints` order).

    - `kp_scale`: position stiffness, times the controller's kp (moteus ``kp_scale``).
    - `kd_scale`: damping, times the controller's kd (moteus ``kd_scale``).

    Empty = 1.0 for every joint (the controller's own gains). Ported from bam_msgs
    `JointImpedance(kp_scale, kd_scale)`. Absolute stiffness per sample, after the generator has
    timed the motion, is `CompliantJointTrajectory`.
    """

    kp_scale: tuple[float, ...] = ()
    kd_scale: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        set_field(self, "kp_scale", _scales("kp_scale", self.kp_scale))
        set_field(self, "kd_scale", _scales("kd_scale", self.kd_scale))

    def kp(self, joint: int) -> float:
        """The kp scale for joint index `joint` (1.0 when unset)."""
        return self.kp_scale[joint] if joint < len(self.kp_scale) else 1.0

    def kd(self, joint: int) -> float:
        """The kd scale for joint index `joint` (1.0 when unset)."""
        return self.kd_scale[joint] if joint < len(self.kd_scale) else 1.0
