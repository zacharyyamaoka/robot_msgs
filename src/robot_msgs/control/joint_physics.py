"""JointPhysics — a joint model's physical parameters: inertia, damping, Coulomb friction, gravity, armature.

The settings of robot_models' inner `joint_model` contract (PEP 0011 there): what a firmware twin's physics model is
configured with, never a real servo's settings (those are `ServoSettings`). Moved here unchanged from
`robot_models.interfaces.joint_model.JointModelSettings` (robot_models PEP 0013 step 2), so a joint model's `physics`
port is a robot_msgs message with a wire layout and like_keras' DataRecorder records it.

ROS has no message for this: a joint's dynamics live in URDF (`<inertial>`, `<dynamics damping friction>`), so it is
unmapped, like ServoSettings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from robot_msgs._core import Msg, set_field
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

_FIELDS = ("inertia_kg_m2", "damping_nm_s_rad", "coulomb_nm", "gravity_nm", "gravity_bottom_rad", "armature_kg_m2")
_SIGNED = ("gravity_bottom_rad",)  # an angle: either sign
_POSITIVE = ("inertia_kg_m2",)  # a body has mass: > 0, never 0


def _checked(name: str, value: object) -> float | None:
    # WHY these exact errors: robot_models' JointModelSettings raised them (via its finite_or_none), and its callers and
    # tests keep working against this type.
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"JointPhysics.{name} is a number, got a bool")
    number = float(value)  # type: ignore[arg-type]
    positive = name in _POSITIVE
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ValueError(f"JointPhysics.{name} must be finite{' and > 0' if positive else ''}, got {number}")
    if name not in _SIGNED and number < 0.0:
        raise ValueError(f"JointPhysics.{name} must be >= 0, got {number}")
    return number


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class JointPhysics(Msg):
    """One joint model's physical parameters from `header.stamp` on, `header.frame_id` the joint (or empty). SI, at the
    joint's output; every field is `None` when the model does not support it (a read) or to leave it as is (a
    configure).

    - `inertia_kg_m2`: kg.m^2, the inertia the joint drives (> 0).
    - `damping_nm_s_rad`: N.m.s/rad, viscous friction.
    - `coulomb_nm`: N.m, Coulomb (dry) friction.
    - `gravity_nm`: N.m, the peak gravity torque (a pendulum's m.g.l).
    - `gravity_bottom_rad`: rad, the joint angle where gravity's torque is zero and the load hangs.
    - `armature_kg_m2`: kg.m^2, rotor inertia added to the joint (MuJoCo's `dof_armature`).

    A model supports only some: a MuJoCo joint has no inertia of its own (its bodies' is), a servo rung may have no
    Coulomb term. Model-specific knobs without a field here ride in `header.meta`.
    """

    inertia_kg_m2: float | None = None
    damping_nm_s_rad: float | None = None
    coulomb_nm: float | None = None
    gravity_nm: float | None = None
    gravity_bottom_rad: float | None = None
    armature_kg_m2: float | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        for name in _FIELDS:
            set_field(self, name, _checked(name, getattr(self, name)))
