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
                WaypointParams(name="start", label="start"),
            ),
            Waypoint(
                at(-0.446, -0.071, -0.505, 180, 0, -25),
                WaypointParams(
                    name="approach",
                    label="approach",
                    arm=ArmParams(joint_angles=ABOVE_ITEM),
                    hand=HandParams(
                        width=OPEN_M, joint_angles=CLAW_OPEN
                    ),
                    path=PathParams(
                        motion="joint",
                        blend_radius=0.02,
                        n_blend_points=3,
                    ),
                ),
            ),
            Waypoint(
                at(-0.447, -0.072, -0.585, 180, 0, -25),
                WaypointParams(
                    name="descend",
                    label="grasp",
                    arm=ArmParams(
                        joint_angles=AT_ITEM, max_speed=0.25
                    ),
                    path=PathParams(
                        motion="line", n_interpolation_points=4
                    ),
                ),
            ),
            Waypoint(
                at(-0.471, -0.060, -0.588, 180, 14, -25),
                WaypointParams(
                    name="close",
                    label="close",
                    arm=ArmParams(sleep_sec=0.2).set_sync(
                        BELT_SPEED, BELT_DIR
                    ),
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
                    arm=ArmParams(
                        sync_at_target_time=True, max_speed=0.25
                    ),
                    path=PathParams(motion="line"),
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
                    path=PathParams(motion="joint"),
                ),
            ),
        ),
    )


if __name__ == "__main__":
    pick = five_bar_pick()
    close = pick["close"].params.arm
    print(
        f"{len(pick)} waypoints, {len(pick.to_path())} path poses in {pick.to_path().header.frame_id!r}"
    )
    print("names:", " -> ".join(pick.names))
    print(
        f"synced at {pick.names[pick.sync_target_index()]!r}: {close.sync_speed} m/s along {tuple(close.sync_dir)}"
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
