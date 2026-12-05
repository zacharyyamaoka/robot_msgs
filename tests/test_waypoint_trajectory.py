"""WaypointTrajectory (proposal A, 2026-12-05): waypoints in space, each with nested typed params."""

import json
import math
import subprocess
import sys
from pathlib import Path as FilePath

import pytest
from catalog import EXAMPLES

from robot_msgs.geometry import PoseStamped, Vector3
from robot_msgs.manipulation import Waypoint as FlatWaypoint
from robot_msgs.manipulation import WaypointAction
from robot_msgs.std import Header
from robot_msgs.trajectory import (
    ArmParams,
    HandParams,
    JointLimits,
    Path,
    PathParams,
    Waypoint,
    WaypointParams,
    WaypointTrajectory,
    WaypointTrajectoryParams,
)

ROOT = FilePath(__file__).parents[1]
PROPOSALS = ROOT / "docs" / "proposals" / "waypoint-trajectory-2026-12-05"


def at(x, y, z, frame="base", stamp=0.0):
    return PoseStamped(Header(stamp, frame), PoseStamped.from_xyz_rpy(x, y, z, math.pi, 0, 0).pose)


def pick(**params) -> WaypointTrajectory:
    return WaypointTrajectory(
        params=WaypointTrajectoryParams(arm_joints=("j1", "j2"), hand_joints=("claw",), **params),
        waypoints=(
            Waypoint(at(0.3, 0.0, 0.3), WaypointParams(name="start", label="start")),
            Waypoint(
                at(0.4, 0.0, 0.1),
                WaypointParams(
                    name="approach",
                    label="approach",
                    hand=HandParams(width=0.055),
                    path=PathParams(motion="joint", blend_radius=0.02, n_blend_points=1),
                ),
            ),
            Waypoint(
                at(0.4, 0.0, 0.02),
                WaypointParams(
                    name="close",
                    label="close",
                    arm=ArmParams(joint_angles=(0.1, -0.4), sleep_sec=0.2).set_sync(0.1, (2, 0, 0)),
                    hand=HandParams(width=0.029, max_effort=20.0, joint_angles=(0.22,)),
                ),
            ),
            Waypoint(
                at(0.4, 0.0, 0.15),
                WaypointParams(name="lift", label="lift", arm=ArmParams(sync_at_target_time=True)),
            ),
        ),
    )


def five_bar_pick() -> WaypointTrajectory:
    """The report's worked example, imported from the proposal file it is shown from."""
    sys.path.insert(0, str(PROPOSALS))
    try:
        import a_waypoint_pairs

        return a_waypoint_pairs.five_bar_pick()
    finally:
        sys.path.remove(str(PROPOSALS))


# ── the shape Zach asked for ──


def test_one_params_per_waypoint_nested_by_body():
    trajectory = pick()
    assert [type(w.params) for w in trajectory] == [WaypointParams] * 4
    close = trajectory["close"]
    assert (close.name, close.label) == ("close", "close")
    assert close.params.hand.width == 0.029 and close.params.hand.joint_angles == (0.22,)
    assert trajectory["approach"].params.path.n_blend_points == 1
    assert trajectory.index_of("lift") == 3 and trajectory[3] is trajectory["lift"]


def test_to_path_is_the_poses_in_order_in_the_shared_frame():
    trajectory = pick()
    path = trajectory.to_path()
    assert isinstance(path, Path) and len(path) == 4
    assert path.header.frame_id == "base" == trajectory.frame_id
    assert path.poses == tuple(w.pose for w in trajectory)
    assert path.positions().shape == (4, 3)
    assert path.positions()[2].tolist() == pytest.approx([0.4, 0.0, 0.02])
    assert path.length() == pytest.approx(math.hypot(0.1, 0.2) + 0.08 + 0.13)


def test_json_round_trip_is_lossless():
    for trajectory in (pick(), five_bar_pick()):
        text = json.dumps(trajectory.to_dict())
        assert WaypointTrajectory.from_dict(json.loads(text)) == trajectory
        assert '"_type": "trajectory/WaypointTrajectory"' in text


def test_the_five_bar_example_is_seven_waypoints_with_one_synced():
    trajectory = five_bar_pick()
    assert trajectory.names == (
        "start",
        "approach",
        "descend",
        "close",
        "lift",
        "release",
        "return",
    )
    synced = [w.name for w in trajectory if w.params.arm.sync_velocity is not None]
    assert synced == ["close"] and trajectory.sync_target_index() == 3
    assert [w.params.hand.width for w in trajectory] == [
        None,
        0.055,
        None,
        0.029,
        None,
        0.055,
        None,
    ]


# ── sync: a Vector3 stored, speed + direction to use ──


def test_sync_speed_and_direction_over_one_stored_vector():
    arm = ArmParams().set_sync(0.1, [0, 3, 0])
    assert arm.sync_velocity == Vector3(0.0, 0.1, 0.0)
    assert arm.sync_speed == pytest.approx(0.1) and tuple(arm.sync_dir) == (0.0, 1.0, 0.0)
    faster = arm.set_sync_speed(0.2)
    assert tuple(faster.sync_velocity) == pytest.approx((0.0, 0.2, 0.0))
    turned = arm.set_sync_dir([1, 0, 0])
    assert tuple(turned.sync_velocity) == pytest.approx((0.1, 0.0, 0.0))
    assert arm.set_sync(0.0, [1, 0, 0]).sync_velocity is None  # speed 0 = not synced
    assert ArmParams().sync_speed == 0.0 and ArmParams().sync_dir is None
    assert arm.sync_velocity == Vector3(0.0, 0.1, 0.0)  # every setter returned a copy
    with pytest.raises(ValueError, match="set_sync"):
        ArmParams().set_sync_dir([1, 0, 0])
    with pytest.raises(ValueError, match="set_sync"):
        ArmParams().set_sync_speed(0.3)


def test_sync_required_and_target():
    trajectory = pick()
    assert trajectory.is_sync_required
    assert trajectory.sync_target_index() == 2
    assert pick(sync_target="lift").sync_target_index() == 3


def test_joint_angles_are_arm_then_hand():
    assert pick().joint_angles() == (None, None, (0.1, -0.4, 0.22), None)


# ── what it refuses ──


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: WaypointParams(name=""), "empty"),
        (lambda: WaypointParams(name="a", label="grab"), "label"),
        (lambda: PathParams(n_blend_points=1.5), "whole"),
        (lambda: PathParams(motion="spline"), "motion"),
        (lambda: PathParams(blend_radius=-0.01), "blend_radius"),
        (lambda: HandParams(width=-0.01), "width"),
        (lambda: HandParams(max_effort=0.0), "max_effort"),
        (lambda: ArmParams(duration=0.0), "duration"),
        (lambda: ArmParams(sleep_sec=-1.0), "sleep_sec"),
        (lambda: ArmParams(joint_angles=(math.nan,)), "joint_angles"),
        (lambda: ArmParams(max_speed=0.0), "max_speed"),
        (lambda: WaypointTrajectory(waypoints=()), "at least one"),
        (lambda: WaypointTrajectory(waypoints=pick().waypoints[:1] * 2), "duplicate"),
        (lambda: WaypointTrajectory(waypoints=pick().waypoints[:2]), "cannot be blended"),
        (lambda: pick(sync_target="nowhere"), "not a waypoint"),
        (lambda: WaypointTrajectoryParams(arm_joints=("a",), hand_joints=("a",)), "twice"),
    ],
)
def test_refuses_bad_values(build, match):
    with pytest.raises(ValueError, match=match):
        build()


def test_refuses_mixed_frames_and_wrong_joint_counts():
    good = pick()
    other_frame = good.waypoints[0].replace(pose=at(0.3, 0.0, 0.3, frame="world"))
    with pytest.raises(ValueError, match="several frames"):
        good.replace(waypoints=(other_frame, *good.waypoints[1:]))
    close = good["close"]
    three = close.replace(
        params=close.params.replace(arm=close.params.arm.replace(joint_angles=(1, 2, 3)))
    )
    with pytest.raises(ValueError, match="3 arm joint angles"):
        good.replace(waypoints=(*good.waypoints[:2], three, good.waypoints[3]))
    limits = JointLimits(joint_names=("x", "y"), max_velocity=[1.0, 1.0])
    wrong = close.replace(
        params=close.params.replace(arm=close.params.arm.replace(joint_limits=limits))
    )
    with pytest.raises(ValueError, match="joint_limits is for"):
        good.replace(waypoints=(*good.waypoints[:2], wrong, good.waypoints[3]))
    with pytest.raises(ValueError, match="is in 'world'"):
        Path(header=Header(frame_id="base"), poses=(at(0, 0, 0, frame="world"),))


# ── the old flat message still works, and converts both ways ──


def test_the_flat_waypoint_action_converts_losslessly_both_ways():
    action = next(m for m in EXAMPLES if isinstance(m, WaypointAction))
    trajectory = action.to_trajectory()
    assert isinstance(trajectory, WaypointTrajectory)
    assert trajectory.to_action() == action
    assert pick().to_action().to_trajectory() == pick()


def test_the_five_bar_claw_angle_without_arm_angles_does_not_fit_the_flat_message():
    # WHY this is the point of the nested hand: the crab claw's angle at `close` is known before
    # IK has resolved the arm, and the flat `joints` (arm + hand in one tuple) cannot say that
    with pytest.raises(ValueError, match="'close' has hand joint angles without arm ones"):
        five_bar_pick().to_action()


def test_renamed_fields_land_where_the_old_ones_were():
    flat = FlatWaypoint(
        name="close",
        pose=at(0.4, 0, 0.02).pose,
        dwell=0.3,
        interpolation_points=2,
        blend_points=5,
        blend_radius=0.01,
        joints=(0.1, -0.4, 0.22),
        target_velocity=Vector3(0.1, 0, 0),
        max_speed=0.2,
    )
    end = FlatWaypoint(name="end", pose=at(0.4, 0, 0.2).pose)
    action = WaypointAction(waypoints=(flat, end), arm_joints=("j1", "j2"), hand_joints=("claw",))
    params = action.to_trajectory()["close"].params
    assert params.arm.sleep_sec == 0.3 and params.arm.max_speed == 0.2
    assert params.path.n_interpolation_points == 2 and params.path.n_blend_points == 5
    assert params.arm.joint_angles == (0.1, -0.4) and params.hand.joint_angles == (0.22,)
    assert params.arm.sync_speed == pytest.approx(0.1)


def test_to_action_refuses_what_the_flat_message_cannot_hold():
    trajectory = pick()
    close = trajectory["close"]
    limits = JointLimits(joint_names=("j1", "j2"), max_velocity=[0.5, 0.5])
    slow = close.replace(
        params=close.params.replace(arm=close.params.arm.replace(joint_limits=limits))
    )
    with pytest.raises(ValueError, match="joint_limits"):
        trajectory.replace(
            waypoints=(*trajectory.waypoints[:2], slow, trajectory.waypoints[3])
        ).to_action()
    stamped = trajectory.waypoints[0].replace(pose=at(0.3, 0.0, 0.3, stamp=1.0))
    with pytest.raises(ValueError, match="stamps"):
        trajectory.replace(waypoints=(stamped, *trajectory.waypoints[1:])).to_action()


# ── packaging ──


@pytest.mark.parametrize(
    "first", ["robot_msgs.trajectory", "robot_msgs.manipulation", "robot_msgs"]
)
def test_imports_in_any_order(first):
    # WHY: the waypoint module imports robot_msgs.manipulation, which imports robot_msgs.trajectory
    code = f"import {first}; from robot_msgs.trajectory import WaypointTrajectory; from robot_msgs.manipulation import WaypointAction"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); {code}",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "script", ["a_waypoint_pairs.py", "b_parallel_lists.py", "c_by_concern.py"]
)
def test_every_proposal_file_runs(script):
    # WHY: the report shows these files' code and output; code shown must run
    result = subprocess.run(
        [sys.executable, str(PROPOSALS / script)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "7 waypoints, 7 path poses in 'base'" in result.stdout
