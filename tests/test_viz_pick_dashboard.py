"""The pick-and-place dashboard (robot_msgs.viz.pick_dashboard): visual meshes moving per body, the current plan only,
the camera's RGB + depth + grasps per look, the arm's stage as a state timeline, and the default blueprint's layout.

Zach, 2026-12-03, on the first pick recording: "no claw showing with the opening and closing ... show the visual mesh not
this like collision mesh ... put in the depth image from the camera ... a standard robot pick and place dashboard ... where
and when the robot is waiting for the claw to close"; "I just want to maybe see like the planned path each time, not this
large continuous path".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

rr = pytest.importorskip("rerun")

from robot_msgs.viz.pick_dashboard import (  # noqa: E402
    STAGES,
    Look,
    Mesh,
    PickRecording,
    Plan,
    blueprint,
    save_pick_dashboard,
    stage_runs,
)

from tests.test_viz_rerun_robot import entities, rows, views  # noqa: E402

BOX = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.05, np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]))


def recording() -> PickRecording:
    t = np.arange(0.0, 2.0, 0.02)
    n = len(t)
    finger = np.stack([np.zeros(n), 0.02 + 0.02 * np.sin(t), np.full(n, 1.0)], axis=1)  # the finger opens and closes
    stage = ["moving"] * 30 + ["claw_closing"] * 20 + ["hold"] * 20 + ["claw_wait"] * 10 + ["planner_wait"] * (n - 80)
    depth = np.full((24, 32), 0.75, np.float32)
    depth[:4, :4] = np.nan
    return PickRecording(
        bodies={"finger": [Mesh(*BOX), Mesh(*BOX, kind="collision")], "tray": [Mesh(*BOX, rgba=(120, 100, 80, 255))]},
        t=t, body_positions={"finger": finger, "tray": np.zeros((n, 3))},
        body_quaternions={"finger": np.tile([0, 0, 0, 1.0], (n, 1)), "tray": np.tile([0, 0, 0, 1.0], (n, 1))},
        tcp_xyz=finger, tcp_speed_mm_s=np.full(n, 100.0), tcp_angular_speed_deg_s=np.zeros(n), stage=stage,
        claw_width_mm=np.linspace(85, 20, n), claw_command_mm=np.full(n, 0.0), path_progress=np.linspace(0, 1, n),
        joint_names=("a",), joints_deg=np.zeros((n, 1)),
        looks=[Look(t=0.5, depth_m=depth, intrinsics=(30.0, 30.0, 16.0, 12.0), camera_to_world=np.diag([1.0, -1.0, -1.0, 1.0]),
                    rgb=np.zeros((24, 32, 3), np.uint8), grasps_xyz=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]),
                    grasps_yaw=np.array([0.0, 1.0]))],
        look_spans=[(0.45, 0.7)],
        plans=[Plan(0.0, "pick-0", finger[:10], ["approach"] * 5 + ["close"] * 5, finger[5]),
               Plan(1.0, "pick-1", finger[10:20], ["approach"] * 10)],
        static_bodies=("tray",))


def test_the_dashboard_logs_meshes_per_body_the_current_plan_the_camera_and_the_stage(tmp_path):
    path = save_pick_dashboard(tmp_path / "pick.rrd", recording())
    found = entities(path)
    assert "/scene/visual/finger/mesh_0" in found and "/scene/collision/finger/mesh_1" in found
    # the finger's body moves on t (the gripper opening and closing is the body poses the recorder logs)
    assert len([r for r in rows(path, "/scene/visual/finger", "Transform3D:translation") if r[0] is not None]) == 100
    # the plan is one entity replaced at each hand-over: two logs, never a growing path
    plans = [r for r in rows(path, "/plan/tcp_path", "LineStrips3D:strips") if r[0] is not None]
    assert [round(r[0], 3) for r in plans] == [0.0, 1.0]
    for entity in ("/camera/image/rgb", "/camera/image/depth", "/camera/image/grasps", "/grasps/candidates", "/stage/arm",
                   "/stage/look", "/claw/width_mm", "/speed/tcp_mm_s", "/progress/segment", "/joints/a"):
        assert entity in found, entity
    depth = rows(path, "/camera/image/depth", "DepthImage:meter")
    assert depth and depth[-1][1] == [1.0]


def test_the_stage_timeline_marks_when_the_arm_waits_for_the_claw():
    rec = recording()
    runs = stage_runs(rec.t, rec.stage)
    assert [state for _, state in runs] == ["moving", "claw_closing", "hold", "claw_wait", "planner_wait"]
    assert runs[1][0] == pytest.approx(0.6) and runs[3][0] == pytest.approx(1.4)
    colours = {state: colour for state, _, colour in STAGES}
    # the claw states are warm (red dominant), the arm moving and the planner wait are not
    assert all(colours[s][0] > colours[s][2] for s in ("claw_closing", "claw_wait", "claw_opening"))
    assert colours["moving"][2] > colours["moving"][0]


def test_the_default_blueprint_is_the_pick_dashboard_with_joints_in_a_second_tab():
    import rerun.blueprint as rrb

    bp = blueprint(recording())
    tabs = bp.root_container
    assert isinstance(tabs, rrb.Tabs) and [c.name for c in tabs.contents][:2] == ["Pick", "Joints"]
    kinds = [type(v).__name__ for v in views(tabs.contents[0])]
    assert kinds[0] == "Spatial3DView" and kinds.count("Spatial2DView") == 2 and "StateTimelineView" in kinds
    assert kinds.count("Spatial3DView") == 2  # the cell, and the claw close-up that follows the TCP
    cell = views(tabs.contents[0])[0]
    contents = " ".join(str(c) for c in cell.contents.contents) if hasattr(cell.contents, "contents") else str(cell.contents)
    assert "collision" not in contents  # collision geometry is logged but not in the default view


def test_the_executed_path_is_only_a_short_trail(tmp_path):
    """The whole run's TCP path was "a large continuous path" nobody could read: only the last TRAIL_S is drawn."""
    from robot_msgs.viz.pick_dashboard import TRAIL_S

    path = save_pick_dashboard(tmp_path / "pick.rrd", recording())
    strips = [value for when, value in rows(path, "/tcp/trail", "LineStrips3D:strips") if when is not None and value]
    assert strips
    longest = max(len(strip[0]) for strip in strips)
    assert longest <= TRAIL_S / 0.02 + 1  # samples every 20 ms in the fixture
