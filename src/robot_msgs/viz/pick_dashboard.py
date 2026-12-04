"""A pick-and-place run as ONE Rerun recording laid out like a standard pick-and-place dashboard.

    from robot_msgs.viz.pick_dashboard import PickRecording, save_pick_dashboard
    save_pick_dashboard("run.rrd", recording)        # then: rerun run.rrd

The default tab ("Pick"):
- left, big: the cell in 3D: every body's VISUAL mesh (the arm, the gripper with its fingers moving as the run recorded them,
  the tray, the belt, the items), the CURRENT planned TCP path only (the trajectory last handed to the controller, coloured by
  stage, its grasp point marked; replaced, never appended, at each new plan), a short trail of the executed TCP (last 2 s)
  and the TCP point coloured by the arm's stage, the camera frustum with its depth projected into the scene;
- right: the overhead camera's RGB with the candidate grasps and the chosen one drawn on it, and its depth image (metres,
  colour-mapped), one frame per look;
- below, on one time axis: the arm's stage as a state timeline (moving / claw closing while the arm waits / waiting for the
  claw to open / claw opening / hold / waiting on the planner, and a separate "look" row), the claw's width against its
  command, the TCP's linear and angular speed, and the active segment's path progress.
A second tab ("Joints") keeps the joint plots; collision geometry is logged under /scene/collision and left out of the
default view (drag it in to see it).

WHY (Zach, 2026-12-03, on the first recording: "no claw showing with the opening and closing. It should be default show the
visual mesh not this like collision mesh. You should put in the depth image from the camera etc. Show this using a standard
robot pick and place dashboard. One thing I want to see is like where and when the robot is waiting for the claw to close";
and "I just want to maybe see like the planned path each time, not this large continuous path"). Layout after Rerun's own
robotics examples (a 3D scene beside the camera images over time-series strips, e.g. the "lerobot" and "ros_node" examples)
and Foxglove's manipulation layouts (3D panel, image panels, a state-transitions panel and plots below).

Inputs are plain arrays (numpy + rerun only; no simulator, no URDF): whoever records the run fills a `PickRecording`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The arm's stage as the state timeline shows it: (state, label, colour). The "arm waiting for the claw" states are the
#: warm ones so they read at a glance.
STAGES: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("moving", "arm moving", (76, 120, 168)),
    ("claw_closing", "claw closing (arm waits)", (245, 133, 24)),
    ("claw_wait", "waiting for the claw to open", (228, 87, 86)),
    ("claw_opening", "claw opening (arm still)", (238, 202, 59)),
    ("hold", "hold (meter's 0.3 s in the air)", (178, 121, 162)),
    ("planner_wait", "waiting on the planner", (160, 160, 160)),
    ("idle", "idle", (90, 90, 90)),
)
STAGE_COLOUR = {state: colour for state, _, colour in STAGES}
LOOK_COLOUR = (84, 162, 75)
TIMELINE = "t"
TRAIL_S = 2.0
MAX_GRASPS_DRAWN = 15


@dataclass
class Mesh:
    """One triangle mesh in its body's frame."""

    vertices: np.ndarray  # V x 3
    triangles: np.ndarray  # F x 3 int
    rgba: tuple[int, int, int, int] = (180, 180, 190, 255)
    kind: str = "visual"  # "visual" | "collision"


@dataclass
class Look:
    """One camera look: the frame, the camera, and the grasps the detector offered (the chosen one flagged)."""

    t: float
    depth_m: np.ndarray  # H x W, NaN = no return
    intrinsics: tuple[float, float, float, float]  # fx, fy, cx, cy
    camera_to_world: np.ndarray  # 4 x 4, OpenCV convention (z forward, y down)
    rgb: np.ndarray | None = None  # H x W x 3 uint8
    grasps_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # world, candidates
    grasps_yaw: np.ndarray = field(default_factory=lambda: np.zeros(0))  # jaw axis about world z


@dataclass
class Plan:
    """One trajectory handed to the controller, as the TCP path it plans (world), with each sample's stage name."""

    t: float  # when it was handed over (the recording's clock)
    name: str
    tcp_xyz: np.ndarray  # N x 3
    stages: Sequence[str]  # N stage names (approach, descend, close, lift, hold, release, ...)
    grasp_xyz: np.ndarray | None = None


@dataclass
class PickRecording:
    """Everything one dashboard shows, on one clock (seconds from the run's start)."""

    bodies: Mapping[str, Sequence[Mesh]]  # body name -> its meshes in the body frame
    t: np.ndarray  # S sample times
    body_positions: Mapping[str, np.ndarray]  # body -> S x 3 (world)
    body_quaternions: Mapping[str, np.ndarray]  # body -> S x 4, xyzw (world)
    tcp_xyz: np.ndarray  # S x 3
    tcp_speed_mm_s: np.ndarray  # S
    tcp_angular_speed_deg_s: np.ndarray  # S
    stage: Sequence[str]  # S, one of STAGES' states
    claw_width_mm: np.ndarray  # S
    claw_command_mm: np.ndarray  # S
    path_progress: np.ndarray  # S, 0..1 of the active segment
    joint_names: Sequence[str] = ()
    joints_deg: np.ndarray | None = None  # S x J
    looks: Sequence[Look] = ()
    look_spans: Sequence[tuple[float, float]] = ()  # (camera trigger, detector answer)
    plans: Sequence[Plan] = ()
    static_bodies: Sequence[str] = ()  # bodies that never move: logged once
    title: str = "pick"
    focus_xyz: tuple[float, float, float] | None = None  # where the 3D view looks on open (the tray); None = auto
    depth_range_m: tuple[float, float] | None = None  # the depth colour map's range; None = the frames' own 2-98 %


def _rr():
    import rerun as rr

    return rr


def _quat_xyzw_from_matrix(R: np.ndarray) -> np.ndarray:
    from robot_msgs.geometry.rotations import quat_from_matrix

    return np.asarray(quat_from_matrix(np.asarray(R, float)), float)


def stage_runs(t: np.ndarray, stage: Sequence[str]) -> list[tuple[float, str]]:
    """(time, state) at every change: what the state timeline is logged from."""
    runs, last = [], None
    for when, state in zip(np.asarray(t, float), stage):
        if state != last:
            runs.append((float(when), str(state)))
            last = state
    return runs


def log_pick_dashboard(rec: PickRecording, stream) -> None:
    rr = _rr()
    t = np.asarray(rec.t, float)
    time = [rr.TimeColumn(TIMELINE, duration=t)]
    stream.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    # the cell: one static mesh per geometry, one transform per body over time
    for body, meshes in rec.bodies.items():
        for index, mesh in enumerate(meshes):
            path = f"scene/{mesh.kind}/{body}/mesh_{index}"
            stream.log(path, rr.Mesh3D(vertex_positions=np.asarray(mesh.vertices, np.float32),
                                       triangle_indices=np.asarray(mesh.triangles, np.uint32),
                                       albedo_factor=list(mesh.rgba)), static=True)
        for kind in ("visual", "collision"):
            if not any(mesh.kind == kind for mesh in meshes):
                continue
            entity = f"scene/{kind}/{body}"
            pos, quat = np.asarray(rec.body_positions[body], float), np.asarray(rec.body_quaternions[body], float)
            if body in rec.static_bodies:
                stream.log(entity, rr.Transform3D(translation=pos[0], quaternion=rr.Quaternion(xyzw=quat[0])), static=True)
            else:
                stream.send_columns(entity, indexes=time, columns=rr.Transform3D.columns(
                    translation=pos, quaternion=quat))
    # the TCP: the point coloured by stage, and its executed path (the view shows only the last 2 s of it)
    colours = np.array([STAGE_COLOUR.get(state, (255, 255, 255)) for state in rec.stage], np.uint8)
    xyz = np.asarray(rec.tcp_xyz, float)
    stream.send_columns("tcp/now", indexes=time, columns=rr.Points3D.columns(
        positions=xyz, colors=colours, radii=np.full(len(t), 0.012)))
    # a frame AT the TCP (the close-up's camera tracks it; a point entity's own origin is the world's)
    stream.send_columns("tcp/frame", indexes=time, columns=rr.Transform3D.columns(translation=xyz))
    stream.log("tcp/frame", rr.Points3D([[0.0, 0.0, 0.0]], radii=0.0), static=True)
    # the executed path: only its last TRAIL_S, redrawn at 10 Hz (a whole run's path is a scribble nobody can read)
    step = max(int(round(0.1 / max(float(np.median(np.diff(t))) if len(t) > 1 else 0.1, 1e-6))), 1)
    for i in range(0, len(t), step):
        lo = int(np.searchsorted(t, t[i] - TRAIL_S))
        if i - lo < 1:
            continue
        stream.set_time(TIMELINE, duration=float(t[i]))
        stream.log("tcp/trail", rr.LineStrips3D([xyz[lo:i + 1]], colors=[(200, 200, 210)], radii=0.0015))
    # the current plan only: the same entity, replaced at each hand-over
    for plan in rec.plans:
        stream.set_time(TIMELINE, duration=float(plan.t))
        pts = np.asarray(plan.tcp_xyz, float)
        segs, cols, labels = [], [], []
        start = 0
        for index in range(1, len(pts) + 1):
            if index == len(pts) or plan.stages[index] != plan.stages[start]:
                segs.append(pts[start:min(index + 1, len(pts))])
                cols.append(_plan_colour(plan.stages[start]))
                labels.append(plan.stages[start])
                start = index
        stream.log("plan/tcp_path", rr.LineStrips3D(segs, colors=cols, radii=0.006, labels=labels, show_labels=False))
        if plan.grasp_xyz is not None:
            stream.log("plan/grasp", rr.Points3D([plan.grasp_xyz], colors=[(245, 133, 24)], radii=0.012))
    # the camera at each look: pinhole + pose, RGB, depth (metres), the grasps on the image and in the scene
    for look in rec.looks:
        stream.set_time(TIMELINE, duration=float(look.t))
        T = np.asarray(look.camera_to_world, float)
        fx, fy, cx, cy = look.intrinsics
        h, w = np.asarray(look.depth_m).shape
        stream.log("camera", rr.Transform3D(translation=T[:3, 3], quaternion=rr.Quaternion(xyzw=_quat_xyzw_from_matrix(T[:3, :3]))))
        stream.log("camera/image", rr.Pinhole(focal_length=[fx, fy], principal_point=[cx, cy], resolution=[w, h],
                                             camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.15))
        if look.rgb is not None:
            stream.log("camera/image/rgb", rr.Image(np.asarray(look.rgb, np.uint8)))
        raw = np.asarray(look.depth_m, np.float32)
        span = rec.depth_range_m
        if span is None and np.isfinite(raw).any():
            span = tuple(float(v) for v in np.nanpercentile(raw, [2, 98]))
        depth = np.nan_to_num(raw, nan=0.0)
        stream.log("camera/image/depth", rr.DepthImage(depth, meter=1.0, colormap="turbo", depth_range=span,
                                                       point_fill_ratio=0.35))
        g = np.asarray(look.grasps_xyz, float).reshape(-1, 3)[:MAX_GRASPS_DRAWN]
        if len(g):
            uv, ends = _project(g, np.asarray(look.grasps_yaw, float)[:len(g)], T, look.intrinsics)
            chosen = [(84, 162, 75)] + [(240, 240, 240)] * (len(g) - 1)
            stream.log("camera/image/grasps", rr.LineStrips2D(ends, colors=chosen, radii=[2.0] + [0.8] * (len(g) - 1)))
            stream.log("camera/image/grasp_centres", rr.Points2D(uv, colors=chosen, radii=[4.0] + [1.5] * (len(g) - 1)))
            stream.log("grasps/candidates", rr.Points3D(g, colors=chosen, radii=[0.01] + [0.004] * (len(g) - 1)))
    # the time-aligned strips
    configured = [state for state, _, _ in STAGES]
    stream.log("stage/arm", rr.StateConfiguration(values=configured, labels=[label for _, label, _ in STAGES],
                                                  colors=[colour for _, _, colour in STAGES]), static=True)
    for when, state in stage_runs(t, rec.stage):
        stream.set_time(TIMELINE, duration=when)
        stream.log("stage/arm", rr.StateChange(state=state))
    stream.log("stage/look", rr.StateConfiguration(values=["look", "-"], labels=["look (photo -> grasps)", ""],
                                                   colors=[LOOK_COLOUR, (30, 30, 30)]), static=True)
    for begin, end in rec.look_spans:
        stream.set_time(TIMELINE, duration=float(begin))
        stream.log("stage/look", rr.StateChange(state="look"))
        stream.set_time(TIMELINE, duration=float(end))
        stream.log("stage/look", rr.StateChange(state="-"))
    for path, values, name, colour in (
            ("claw/width_mm", rec.claw_width_mm, "pad gap", (245, 133, 24)),
            ("claw/command_mm", rec.claw_command_mm, "request", (120, 120, 120)),
            ("speed/tcp_mm_s", rec.tcp_speed_mm_s, "TCP speed [mm/s]", (76, 120, 168)),
            ("angular/tcp_deg_s", rec.tcp_angular_speed_deg_s, "TCP angular speed [deg/s]", (84, 162, 75)),
            ("progress/segment", rec.path_progress, "path progress [0..1]", (178, 121, 162))):
        stream.log(path, rr.SeriesLines(names=name, colors=[colour]), static=True)
        stream.send_columns(path, indexes=time, columns=rr.Scalars.columns(scalars=np.asarray(values, float)))
    if rec.joints_deg is not None:
        for j, name in enumerate(rec.joint_names):
            stream.send_columns(f"joints/{name}", indexes=time,
                                columns=rr.Scalars.columns(scalars=np.asarray(rec.joints_deg, float)[:, j]))


def _plan_colour(stage: str) -> tuple[int, int, int]:
    return {"approach": (76, 120, 168), "claw_wait": (228, 87, 86), "descend": (110, 160, 210),
            "close": (245, 133, 24), "lift": (84, 162, 75), "hold": (178, 121, 162), "release": (238, 202, 59)}.get(
        stage, (150, 150, 150))


def _project(xyz: np.ndarray, yaw: np.ndarray, camera_to_world: np.ndarray, intrinsics) -> tuple[np.ndarray, list]:
    """Grasp centres and their jaw axes (25 mm each way) in pixels."""
    fx, fy, cx, cy = intrinsics
    world_to_camera = np.linalg.inv(camera_to_world)

    def px(points):
        p = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        return np.stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy], axis=1)

    axis = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=1) * 0.025
    a, b = px(xyz - axis), px(xyz + axis)
    return px(xyz), [np.stack([a[i], b[i]]) for i in range(len(xyz))]


def blueprint(rec: PickRecording, strip_s: float = 6.0):
    import rerun.blueprint as rrb

    eye = None
    if rec.focus_xyz is not None:
        focus = np.asarray(rec.focus_xyz, float)
        eye = rrb.EyeControls3D(position=focus + np.array([0.75, -0.75, 0.55]), look_target=focus, eye_up=[0, 0, 1])
    cell = rrb.Spatial3DView(
        origin="/", name="Cell (current plan: blue approach, orange close, green lift; TCP dot = stage colour)",
        # WHY the camera's frame and frustum but not its images: the depth projected into the scene read as a field of
        # dots over everything (drag /camera/image/depth in to see it projected)
        contents=["+ /scene/visual/**", "+ /tcp/**", "+ /plan/**", "+ /grasps/**", "+ /camera", "+ /camera/image"],
        eye_controls=eye,
    )
    closeup = rrb.Spatial3DView(
        origin="/", name="Claw close-up (follows the TCP: the fingers opening and closing)",
        contents=["+ /scene/visual/**", "+ /tcp/now", "+ /tcp/frame", "+ /plan/**"],
        eye_controls=None if rec.focus_xyz is None else rrb.EyeControls3D(
            kind="Orbital", position=np.asarray(rec.focus_xyz, float) + np.array([0.20, -0.26, 0.22]),
            look_target=np.asarray(rec.focus_xyz, float), tracking_entity="/tcp/frame", eye_up=[0, 0, 1]),
    )
    camera = rrb.Vertical(
        closeup,
        rrb.Spatial2DView(origin="/camera/image", name="Camera RGB + grasps",
                          contents=["+ /camera/image/rgb", "+ /camera/image/grasps", "+ /camera/image/grasp_centres"]),
        rrb.Spatial2DView(origin="/camera/image", name="Depth [m]",
                          contents=["+ /camera/image/depth", "+ /camera/image/grasp_centres"]),
    )
    # WHY a window around the playhead (a whole run's stages are a barcode at full width): the last 6 s and the next 2 s,
    # a few cycles, so every band and its label reads; zoom out in the view to see the run
    window = rrb.VisibleTimeRange(TIMELINE, start=rrb.TimeRangeBoundary.cursor_relative(seconds=-strip_s),
                                  end=rrb.TimeRangeBoundary.cursor_relative(seconds=2.0))
    strips = rrb.Vertical(
        rrb.StateTimelineView(origin="/stage", name="Arm stage (warm = waiting on the claw)", time_ranges=window,
                              time_view=rrb.TimeAxis(view_range=rrb.TimeRange(
                                  start=rrb.TimeRangeBoundary.cursor_relative(seconds=-strip_s),
                                  end=rrb.TimeRangeBoundary.cursor_relative(seconds=2.0)))),
        rrb.TimeSeriesView(origin="/claw", name="Claw: pad gap vs request [mm]", time_ranges=window),
        rrb.Horizontal(rrb.TimeSeriesView(origin="/speed", name="TCP speed [mm/s]", time_ranges=window),
                       rrb.TimeSeriesView(origin="/angular", name="TCP angular speed [deg/s]", time_ranges=window),
                       rrb.TimeSeriesView(origin="/progress", name="Path progress", time_ranges=window)),
        row_shares=[1.3, 1, 1],
    )
    pick = rrb.Vertical(rrb.Horizontal(cell, camera, column_shares=[2.2, 1]), strips, row_shares=[3, 2], name="Pick")
    joints = rrb.TimeSeriesView(origin="/joints", name="Joints")  # degrees
    return rrb.Blueprint(rrb.Tabs(pick, joints), rrb.TimePanel(state="collapsed"), collapse_panels=True)


def save_pick_dashboard(path: str | Path, rec: PickRecording, *, application_id: str = "robot_msgs") -> Path:
    rr = _rr()
    stream = rr.RecordingStream(application_id)
    stream.save(str(path), default_blueprint=blueprint(rec))
    log_pick_dashboard(rec, stream)
    stream.flush()
    return Path(path)


__all__ = ["LOOK_COLOUR", "STAGES", "Look", "Mesh", "PickRecording", "Plan", "blueprint", "log_pick_dashboard",
           "save_pick_dashboard", "stage_runs"]
