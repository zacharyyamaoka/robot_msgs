"""The measured joint state and verified homing status supplied to a skill."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from robot_msgs._core import FrozenDict, Msg, set_field
from robot_msgs.control.joint_table import JointTable
from robot_msgs.control.servo_state import ServoState
from robot_msgs.sensor import JointState


@dataclass(frozen=True, eq=False, repr=False)
class ObservedState(Msg):
    """Joint-frame measurements plus homing evidence and their source."""

    joints: JointState
    homed: Mapping[str, bool]
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.joints, JointState):
            raise TypeError("ObservedState.joints must be a JointState")
        if not isinstance(self.source, str):
            raise TypeError("ObservedState.source must be a string")
        for joint, verified in self.homed.items():
            if not isinstance(joint, str) or not isinstance(verified, bool):
                raise TypeError("ObservedState.homed must map joint names to bools")
        set_field(self, "homed", FrozenDict(self.homed))

    @classmethod
    def from_servo_state(cls, state: ServoState, table: JointTable) -> ObservedState:
        """Use the table for servo-keyed samples and preserve joint-named samples as supplied."""
        # WHY use the names first: a joint-named sample has already received the table's frame shift.
        # Applying it again would move the skill's starting pose.
        if not all(name in table.joints for name in state.name):
            state = table.to_joints(state)
        joints = state.joint_state()
        # WHY false even for nonzero offsets: installation and homing use the same offset field.
        # Only separate evidence can verify the reference.
        homed = {name: False for name in joints.name}
        return cls(joints, homed, joints.header.meta.get("source", "servo_state"))
