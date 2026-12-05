"""Proposal A — a list of Waypoint(pose, params); params nested by body: arm / hand / path. BUILT on this branch.

    uv run --directory /home/bam/robot_msgs python docs/proposals/waypoint-trajectory-2026-12-05/a_waypoint_pairs.py

The types are the real ones in robot_msgs.trajectory (src/robot_msgs/trajectory/waypoint_trajectory.py).
"""

from __future__ import annotations

from fivebar import (
    ABOVE_ITEM, ARM_JOINTS, AT_ITEM, BELT_DIR, BELT_SPEED, CLAW_OPEN, CLAW_SHUT, GRASP_M, HAND_JOINTS, OPEN_M, at,
)  # fmt: skip

from robot_msgs.trajectory import (
    ArmParams,
    HandParams,
    PathParams,
    PointParams,
    Waypoint,
    WaypointParams,
    WaypointTrajectory,
    WaypointTrajectoryParams,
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
                WaypointParams(label="start", type="start"),
            ),
            Waypoint(
                at(-0.446, -0.071, -0.505, 180, 0, -25),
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
            ),
            Waypoint(
                at(-0.447, -0.072, -0.585, 180, 0, -25),
                WaypointParams(
                    label="descend",
                    type="grasp",
                    arm=ArmParams(
                        joint_angles=AT_ITEM, max_speed=0.25
                    ),
                    path=PathParams(
                        shape="LIN", n_interpolation_points=4
                    ),
                ),
            ),
            Waypoint(
                at(-0.471, -0.060, -0.588, 180, 14, -25),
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
            ),
            Waypoint(
                at(-0.469, -0.060, -0.508, 180, 14, -25),
                WaypointParams(
                    label="lift",
                    type="lift",
                    point=PointParams(sync_at_target_time=True),
                    arm=ArmParams(max_speed=0.25),
                    path=PathParams(shape="LIN"),
                ),
            ),
            Waypoint(
                at(-0.446, -0.071, -0.505, 180, 0, -25),
                WaypointParams(
                    label="release",
                    type="release",
                    hand=HandParams(
                        width=OPEN_M, joint_angles=CLAW_OPEN
                    ),
                ),
            ),
            Waypoint(
                at(-0.244, -0.087, -0.474, 90, -2, 90),
                WaypointParams(
                    label="return",
                    type="ready",
                    path=PathParams(shape="PTP"),
                ),
            ),
        ),
    )


if __name__ == "__main__":
    pick = five_bar_pick()
    close = pick["close"].params.point
    print(
        f"{len(pick)} waypoints, {len(pick.to_path())} path poses in {pick.to_path().header.frame_id!r}"
    )
    print("names:", " -> ".join(pick.labels))
    print(
        f"synced at {pick.labels[pick.sync_target_index()]!r}: {close.sync_speed} m/s along {tuple(close.sync_dir)}"
    )
    print(
        "widths (mm):",
        [
            None
            if w.params.hand.width is None
            else round(w.params.hand.width * 1000)
            for w in pick
        ],
    )
