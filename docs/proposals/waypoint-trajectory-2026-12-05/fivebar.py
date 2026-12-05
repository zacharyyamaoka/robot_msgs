"""What all three proposals share: the five-bar's real 7-waypoint pick, as numbers.

Source: a seed-7 sim pick on the five-bar (bam_ws reports/media/fivebar-waypoints-2026-12-04/captures/today.json,
call 0, captured by pick_loop_agent docs/fivebar_waypoints_capture.py): the grasp centre in the base frame, the claw's
tilt, the six arm joint targets and the claw angle. Rounded to the millimetre and the degree.
"""

from __future__ import annotations

import math

from robot_msgs.geometry import PoseStamped

FRAME = "base"
ARM_JOINTS = ("j1", "j2", "c1", "w1", "w2", "w3")
HAND_JOINTS = ("claw",)

OPEN_M = 0.055  # the grasp's pre-grasp width
GRASP_M = 0.029  # the item's width
BELT_SPEED = 0.10  # m/s (illustrative: one synced waypoint)
BELT_DIR = (1.0, 0.0, 0.0)

# the arm's joint targets the planner resolved (rad), and the claw's angle (rad): open, shut on the item
ABOVE_ITEM = (-0.060, 0.340, -5.686, 0.676, 1.479, 2.002)
AT_ITEM = (-0.045, 0.176, -5.549, 0.940, 1.465, 1.997)
CLAW_OPEN = (0.717,)
CLAW_SHUT = (0.219,)


def at(
    x: float,
    y: float,
    z: float,
    roll_deg: float,
    pitch_deg: float,
    yaw_deg: float,
) -> PoseStamped:
    """The grasp centre's pose in the base frame, angles in degrees."""
    r, p, w = (
        math.radians(a) for a in (roll_deg, pitch_deg, yaw_deg)
    )
    return PoseStamped.from_xyz_rpy(
        x, y, z, r, p, w, frame_id=FRAME
    )
