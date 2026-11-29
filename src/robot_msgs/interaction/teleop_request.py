"""TeleopRequest — one teleop sample: a velocity per named joint, in SI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_msgs._core import Array, frozen_array, set_field
from robot_msgs.interaction.user_request import UserRequest


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class TeleopRequest(UserRequest):
    """`velocity[i]` is what the user wants joint `name[i]` to move at, now.

    - `name`: the joints the sample drives, unique, as in `JointState.name`.
    - `velocity`: float64, one per name, rad/s (m/s for a prismatic joint). WHY SI: robot_msgs
      is SI throughout; a front-end that shows degrees converts at its edge.
    - `text`: what the user did (``"/jog 40"``, ``"stick x=+0.4"``), kept as said.

    A sample is a request like any other, so it is answered by id; the robot decides how long a
    sample stays valid (a dead-man timeout). Mirrors control_msgs/JointJog's joint_names +
    velocities, without its displacements and duration.
    """

    name: tuple[str, ...]
    velocity: Array

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.name, str):
            raise TypeError(
                f"TeleopRequest.name is a tuple of joint names; got the string {self.name!r} "
                f"(write ({self.name!r},))"
            )
        names = tuple(str(name) for name in self.name)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"TeleopRequest.name has duplicate names: {duplicates}")
        set_field(self, "name", names)
        velocity = frozen_array(self.velocity)
        if velocity.ndim != 1 or len(velocity) != len(names):
            raise ValueError(
                f"TeleopRequest.velocity must hold one number per name: {len(names)} names, "
                f"velocity of shape {velocity.shape}"
            )
        if not np.all(np.isfinite(velocity)):
            raise ValueError(f"TeleopRequest.velocity must be finite, got {velocity.tolist()}")
        set_field(self, "velocity", velocity)

    def velocity_of(self, joint: str) -> float:
        """The velocity asked of `joint`, as a Python float."""
        try:
            return float(self.velocity[self.name.index(joint)])
        except ValueError:
            raise KeyError(f"TeleopRequest drives no joint {joint!r}; names: {self.name}") from None
