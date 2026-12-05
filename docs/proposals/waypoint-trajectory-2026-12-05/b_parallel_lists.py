"""Proposal B — parallel lists: path: Path + params: list[WaypointParams] + global_params. NOT built.

    uv run --directory /home/bam/robot_msgs python docs/proposals/waypoint-trajectory-2026-12-05/b_parallel_lists.py

bam_msgs' original shape (WaypointAction.waypoints: list[PoseStamped] + params: list[WaypointParams] + context), with
the poses held directly as a robot_msgs `Path`. The per-waypoint params are A's, unchanged (arm / hand / path), so the
ONLY difference from A is where the pose sits: in a list beside its params, not beside them in one object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fivebar import (
    ABOVE_ITEM, ARM_JOINTS, AT_ITEM, BELT_DIR, BELT_SPEED, CLAW_OPEN, CLAW_SHUT, GRASP_M, HAND_JOINTS, FRAME, OPEN_M,
    at,
)  # fmt: skip

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry import PoseStamped
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std import Header
from robot_msgs.trajectory import (
    ArmParams,
    HandParams,
    Path,
    PathParams,
    PointParams,
    WaypointParams,
    WaypointTrajectoryParams,
)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class WaypointTrajectory(Msg):
    """`path.poses[i]` is waypoint i; `params[i]` is what happens there; `global_params` hold for all."""

    path: Path
    params: tuple[WaypointParams, ...]
    global_params: WaypointTrajectoryParams = field(
        default_factory=WaypointTrajectoryParams
    )

    def __post_init__(self) -> None:
        expect_type("WaypointTrajectory.path", self.path, Path)
        set_field(self, "params", tuple(self.params))
        if len(self.params) != len(self.path):
            # WHY a check, not a type: two lists can drift apart; one list of pairs (A) cannot
            raise ValueError(
                f"{len(self.path)} poses but {len(self.params)} params"
            )
        if not self.params:
            raise ValueError(
                "WaypointTrajectory needs at least one waypoint"
            )
        names = [p.label for p in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate waypoint names: {names}")
        if self.params[-1].path.blend_radius != 0.0:
            raise ValueError("the last waypoint cannot be blended")

    def __len__(self) -> int:
        return len(self.params)

    def __getitem__(
        self, key: int | str
    ) -> tuple[PoseStamped, WaypointParams]:
        i = (
            [p.label for p in self.params].index(key)
            if isinstance(key, str)
            else key
        )
        return self.path.poses[i], self.params[i]

    def to_path(self) -> Path:
        return self.path  # free: it already is one


def five_bar_pick() -> WaypointTrajectory:
    return WaypointTrajectory(
        global_params=WaypointTrajectoryParams(
            tool_frame="grasp_centre",
            arm_joints=ARM_JOINTS,
            hand_joints=HAND_JOINTS,
        ),
        path=Path(
            header=Header(frame_id=FRAME),
            poses=(
                at(-0.244, -0.087, -0.474, 90, -2, 90),  # start
                at(-0.446, -0.071, -0.505, 180, 0, -25),  # approach
                at(-0.447, -0.072, -0.585, 180, 0, -25),  # descend
                at(-0.471, -0.060, -0.588, 180, 14, -25),  # close
                at(-0.469, -0.060, -0.508, 180, 14, -25),  # lift
                at(-0.446, -0.071, -0.505, 180, 0, -25),  # release
                at(-0.244, -0.087, -0.474, 90, -2, 90),  # return
            ),
        ),
        params=(
            WaypointParams(label="start", type="start"),
            WaypointParams(
                label="approach",
                type="approach",
                arm=ArmParams(joint_angles=ABOVE_ITEM),
                hand=HandParams(
                    width=OPEN_M, joint_angles=CLAW_OPEN
                ),
                path=PathParams(
                    shape="PTP",
                    blend_radius=0.02,
                    n_blend_points=3,
                ),
            ),
            WaypointParams(
                label="descend",
                type="grasp",
                arm=ArmParams(joint_angles=AT_ITEM, max_speed=0.25),
                path=PathParams(
                    shape="LIN", n_interpolation_points=4
                ),
            ),
            WaypointParams(
                label="close",
                type="close",
                arm=ArmParams(sleep_sec=0.2),
                point=PointParams().set_sync(BELT_SPEED, BELT_DIR),
                hand=HandParams(
                    width=GRASP_M,
                    max_effort=20.0,
                    joint_angles=CLAW_SHUT,
                ),
            ),
            WaypointParams(
                label="lift",
                type="lift",
                point=PointParams(sync_at_target_time=True),
                arm=ArmParams(max_speed=0.25),
                path=PathParams(shape="LIN"),
            ),
            WaypointParams(
                label="release",
                type="release",
                hand=HandParams(
                    width=OPEN_M, joint_angles=CLAW_OPEN
                ),
            ),
            WaypointParams(
                label="return",
                type="ready",
                path=PathParams(shape="PTP"),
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
    pose, params = pick["close"]
    print(
        f"{len(pick)} waypoints, {len(pick.to_path())} path poses in {pick.to_path().header.frame_id!r}"
    )
    print("names:", " -> ".join(p.label for p in pick.params))
    print(
        f"close at z={pose.pose.position.z:.3f} m, synced {params.point.sync_speed} m/s along {tuple(params.point.sync_dir)}"
    )
    try:
        pick.replace(params=pick.params[:-1])
    except ValueError as error:
        print("drop one param ->", error)
