"""Proposal C — a list of Waypoint(pose, params); params grouped by CONCERN: motion / sync / blend / hand / limits. NOT built.

    uv run --directory /home/bam/robot_msgs python docs/proposals/waypoint-trajectory-2026-12-05/c_by_concern.py

Same outer shape as A (a list of pairs + trajectory params); the difference is inside WaypointParams: one group per
question a planner asks ("how do I get there?", "is it moving?", "how do I round the corner?", "what does the hand
do?", "how fast may I go?") instead of one group per body part.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fivebar import (
    ABOVE_ITEM, ARM_JOINTS, AT_ITEM, BELT_DIR, BELT_SPEED, CLAW_OPEN, CLAW_SHUT, GRASP_M, HAND_JOINTS, OPEN_M, at,
)  # fmt: skip

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry import PoseStamped, Vector3
from robot_msgs.manipulation import CartesianLimits
from robot_msgs.manipulation.waypoint import (
    WaypointLabel,
    WaypointMotion,
)
from robot_msgs.trajectory import (
    HandParams,
    JointLimits,
    Path,
    WaypointTrajectoryParams,
)
from robot_msgs.std import Header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class MotionParams(Msg):
    """How the tool gets here: PTP or LIN, how long, how fast, the arm's resolved joint target, the wait."""

    motion: WaypointMotion | None = None
    duration: float | None = None
    max_speed: float | None = None
    sleep_sec: float = 0.0
    joint_angles: tuple[float, ...] | None = None


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class SyncParams(Msg):
    """Whether this waypoint rides a moving target. `velocity` stored; speed / dir are the access."""

    velocity: Vector3 | None = None
    at_target_time: bool = False

    @property
    def speed(self) -> float:
        return (
            0.0 if self.velocity is None else self.velocity.norm()
        )

    @property
    def dir(self) -> Vector3 | None:
        return (
            None if not self.speed else self.velocity.normalized()
        )

    def set(self, speed: float, direction: Any) -> SyncParams:
        return self.replace(
            velocity=Vector3.from_array(
                list(direction)
            ).normalized()
            * speed
            if speed
            else None
        )


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class BlendParams(Msg):
    """How the path is shaped into and around this corner."""

    blend_radius: float = 0.0
    n_blend_points: int = 0
    n_interpolation_points: int = 0


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class LimitParams(Msg):
    """Tighter limits on the segment ending here; None = the trajectory's."""

    arm: JointLimits | None = None
    hand: JointLimits | None = None
    cartesian: CartesianLimits | None = None


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class WaypointParams(Msg):
    name: str
    label: WaypointLabel | None = None
    motion: MotionParams = field(default_factory=MotionParams)
    sync: SyncParams = field(default_factory=SyncParams)
    blend: BlendParams = field(default_factory=BlendParams)
    hand: HandParams = field(default_factory=HandParams)
    limits: LimitParams = field(default_factory=LimitParams)


@dataclass(frozen=True, eq=False, repr=False)
class Waypoint(Msg):
    pose: PoseStamped
    params: WaypointParams


@dataclass(frozen=True, eq=False, repr=False)
class WaypointTrajectory(Msg):
    waypoints: tuple[Waypoint, ...]
    params: WaypointTrajectoryParams = field(
        default_factory=WaypointTrajectoryParams
    )

    def __post_init__(self) -> None:
        set_field(self, "waypoints", tuple(self.waypoints))
        if (
            self.waypoints
            and self.waypoints[-1].params.blend.blend_radius != 0.0
        ):
            raise ValueError("the last waypoint cannot be blended")

    def __getitem__(self, key: int | str) -> Waypoint:
        return (
            next(w for w in self.waypoints if w.params.name == key)
            if isinstance(key, str)
            else self.waypoints[key]
        )

    def to_path(self) -> Path:
        frame = self.waypoints[0].pose.header.frame_id
        return Path(
            header=Header(frame_id=frame),
            poses=tuple(w.pose for w in self.waypoints),
        )


def five_bar_pick() -> WaypointTrajectory:
    return WaypointTrajectory(
        params=WaypointTrajectoryParams(
            tool_frame="grasp_centre",
            arm_joints=ARM_JOINTS,
            hand_joints=HAND_JOINTS,
        ),
        waypoints=(
            Waypoint(
                at(-0.244, -0.087, -0.474, 90, -2, 90),
                WaypointParams(name="start", label="start"),
            ),
            Waypoint(
                at(-0.446, -0.071, -0.505, 180, 0, -25),
                WaypointParams(
                    name="approach",
                    label="approach",
                    motion=MotionParams(
                        motion="joint", joint_angles=ABOVE_ITEM
                    ),
                    blend=BlendParams(
                        blend_radius=0.02, n_blend_points=3
                    ),
                    hand=HandParams(
                        width=OPEN_M, joint_angles=CLAW_OPEN
                    ),
                ),
            ),
            Waypoint(
                at(-0.447, -0.072, -0.585, 180, 0, -25),
                WaypointParams(
                    name="descend",
                    label="grasp",
                    motion=MotionParams(
                        motion="line",
                        max_speed=0.25,
                        joint_angles=AT_ITEM,
                    ),
                    blend=BlendParams(n_interpolation_points=4),
                ),
            ),
            Waypoint(
                at(-0.471, -0.060, -0.588, 180, 14, -25),
                WaypointParams(
                    name="close",
                    label="close",
                    motion=MotionParams(sleep_sec=0.2),
                    sync=SyncParams().set(BELT_SPEED, BELT_DIR),
                    hand=HandParams(
                        width=GRASP_M,
                        max_effort=20.0,
                        joint_angles=CLAW_SHUT,
                    ),
                ),
            ),
            Waypoint(
                at(-0.469, -0.060, -0.508, 180, 14, -25),
                WaypointParams(
                    name="lift",
                    label="lift",
                    motion=MotionParams(
                        motion="line", max_speed=0.25
                    ),
                    sync=SyncParams(at_target_time=True),
                ),
            ),
            Waypoint(
                at(-0.446, -0.071, -0.505, 180, 0, -25),
                WaypointParams(
                    name="release",
                    label="release",
                    hand=HandParams(
                        width=OPEN_M, joint_angles=CLAW_OPEN
                    ),
                ),
            ),
            Waypoint(
                at(-0.244, -0.087, -0.474, 90, -2, 90),
                WaypointParams(
                    name="return",
                    label="ready",
                    motion=MotionParams(motion="joint"),
                ),
            ),
        ),
    )


if __name__ == "__main__":
    import json

    pick = five_bar_pick()
    assert (
        WaypointTrajectory.from_dict(
            json.loads(json.dumps(pick.to_dict()))
        )
        == pick
    )
    sync = pick["close"].params.sync
    print(
        f"{len(pick.waypoints)} waypoints, {len(pick.to_path())} path poses in {pick.to_path().header.frame_id!r}"
    )
    print(
        "names:", " -> ".join(w.params.name for w in pick.waypoints)
    )
    print(
        f"synced at 'close': {sync.speed} m/s along {tuple(sync.dir)}"
    )
