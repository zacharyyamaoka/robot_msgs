"""WaypointTrajectory — waypoints in space, each with its own typed parameters.

WHY this shape (Zach, 2026-12-05): "the key idea is waypoints in space, with associated parameters
on each one". One `Waypoint` is a pose plus its `WaypointParams`, so "at a glance you see the same
number of params as waypoints"; the params nest by what they drive (`point` / `arm` / `hand` /
`path`), "big
beefy well-defined datatypes", never a huge flat list. Settings for the whole motion live once, in
`WaypointTrajectoryParams`. ``trajectory.to_path()`` keeps only the poses (a `Path`, rviz's
nav_msgs/Path) for viewers. bam_msgs' WaypointAction(waypoints, params, context) is the ancestor;
proposals A / B / C and why A: robot_msgs docs/proposals/waypoint-trajectory-2026-12-05/.

It has no timing yet, but in spirit it is a trajectory: the generator turns it into a
`JointTrajectory`. It replaces `robot_msgs.manipulation.WaypointAction` (one flat `Waypoint` per
point), which stays importable while consumers move: ``action.to_trajectory()`` and
``trajectory.to_action()`` convert losslessly.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry import PoseStamped, Vector3
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.manipulation._common import non_negative, positive

# WHY the submodules, not robot_msgs.manipulation: manipulation imports robot_msgs.trajectory, so
# reaching through its package here would close an import cycle.
from robot_msgs.manipulation.cartesian_limits import CartesianLimits
from robot_msgs.sensor import JointState
from robot_msgs.std import Header
from robot_msgs.trajectory.grasp_params import GraspParams
from robot_msgs.trajectory.joint_impedance import JointImpedance
from robot_msgs.trajectory.joint_limits import JointLimits
from robot_msgs.trajectory.path import Path
from robot_msgs.trajectory.path_tolerance import PathTolerance
from robot_msgs.trajectory.waypoint_type import WAYPOINT_TYPES, WaypointType

PathShape = Literal["PTP", "LIN"]
"""How the segment ending at a waypoint is shaped: ``PTP`` (point to point: every joint linear in
one progress) or ``LIN`` (the tool on a straight line). WHY these names (Zach, 2026-12-05): "rename
motion to shape PTP LIN" - the industrial (KUKA / Pilz) move names; bam_msgs ArmParams.planner
was "ptp" / "lin". The flat `manipulation.Waypoint.motion` keeps ``joint`` / ``line``
(`SHAPE_FROM_MOTION`)."""

SHAPES: tuple[str, ...] = PathShape.__args__  # type: ignore[attr-defined]

#: the flat `manipulation.Waypoint.motion` value each shape was, and back
SHAPE_FROM_MOTION: dict[str, str] = {"joint": "PTP", "line": "LIN"}
MOTION_FROM_SHAPE: dict[str, str] = {v: k for k, v in SHAPE_FROM_MOTION.items()}


def _joint_angles(owner: str, value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    angles = tuple(float(q) for q in value)
    if not angles or not all(math.isfinite(q) for q in angles):
        raise ValueError(f"{owner}.joint_angles must be finite numbers, got {value!r}")
    return angles


def _whole(owner: str, name: str, value: Any) -> int:
    if int(value) != value or value < 0:
        raise ValueError(f"{owner}.{name} must be a whole number >= 0, got {value!r}")
    return int(value)


# ── per-waypoint parameters ──────────────────────────────────────────────────


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class PathParams(Msg):
    """How the path is shaped on the segment ending at this waypoint, and at its corner.

    - `shape`: ``"PTP"`` (every joint linear in one progress) or ``"LIN"`` (the tool on a straight
      line), `PathShape`; `None` = the generator decides.
    - `n_interpolation_points`: extra Cartesian points on the straight segment ending here.
    - `blend_radius` (m): round this corner with an arc of that radius (0 = stop at it; the last
      waypoint must be 0). `n_blend_points`: points on that arc; 1 adds one point between.
    """

    shape: PathShape | None = None
    n_interpolation_points: int = 0
    blend_radius: float = 0.0
    n_blend_points: int = 0

    def __post_init__(self) -> None:
        if self.shape is not None and self.shape not in SHAPES:
            raise ValueError(f"PathParams.shape {self.shape!r} is not one of {SHAPES}")
        for name in ("n_interpolation_points", "n_blend_points"):
            set_field(self, name, _whole("PathParams", name, getattr(self, name)))
        set_field(
            self,
            "blend_radius",
            non_negative("PathParams", "blend_radius", self.blend_radius, allow_none=False),
        )


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class PointParams(Msg):
    """How the waypoint itself moves: still, or riding on a moving target (a conveyor).

    WHY on the point, not the arm (Zach, 2026-12-05): "the sync_speed should apply to the point,
    not the arm... although it's the arm that will plan for the moving thing, it's the point that
    is moving."

    - `sync_velocity` (m/s, the trajectory's frame): the point's velocity; the generator solves for
      when the arm gets there. `None` = a fixed point. Read and write it as a speed and a
      direction: `sync_speed`, `sync_dir`, `set_sync_speed`, `set_sync_dir`, `set_sync`. WHY a
      Vector3 inside (Zach, 2026-12-05): one value is the stored truth; speed + direction is the
      ergonomic access (bam_msgs stored sync_dir + sync_speed).
    - `sync_at_target_time`: keep the offset the target had at the sync waypoint, without chasing
      it further (a lift after the close).
    """

    sync_velocity: Vector3 | None = None
    sync_at_target_time: bool = False

    def __post_init__(self) -> None:
        if self.sync_velocity is not None:
            expect_type("PointParams.sync_velocity", self.sync_velocity, Vector3)
            v = self.sync_velocity
            if not all(math.isfinite(c) for c in (v.x, v.y, v.z)):
                raise ValueError("PointParams.sync_velocity must be finite")
        set_field(self, "sync_at_target_time", bool(self.sync_at_target_time))

    # ── sync: a speed and a direction over the stored Vector3 ──

    @property
    def sync_speed(self) -> float:
        """|sync_velocity| in m/s; 0.0 when not synced."""
        return 0.0 if self.sync_velocity is None else self.sync_velocity.norm()

    @property
    def sync_dir(self) -> Vector3 | None:
        """The unit direction the target moves in; `None` when not synced."""
        if self.sync_velocity is None or self.sync_speed == 0.0:
            return None
        return self.sync_velocity.normalized()

    def set_sync(self, speed: float, direction: Any) -> PointParams:
        """A copy synced to a target moving at `speed` (m/s) along `direction` (any length).

        A speed of 0 clears the sync (`sync_velocity` = None)."""
        speed = non_negative("PointParams", "sync speed", speed, allow_none=False)
        if speed == 0.0:
            return self.replace(sync_velocity=None)
        unit = Vector3.from_array(list(direction)).normalized()
        return self.replace(sync_velocity=unit * speed)

    def set_sync_speed(self, speed: float) -> PointParams:
        """A copy with the sync speed changed and its direction kept."""
        if self.sync_dir is None:
            if speed == 0.0:
                return self
            raise ValueError(
                "PointParams has no sync direction to keep; use set_sync(speed, direction)"
            )
        return self.set_sync(speed, self.sync_dir)

    def set_sync_dir(self, direction: Any) -> PointParams:
        """A copy with the sync direction changed and its speed kept.

        WHY it refuses at speed 0: the stored Vector3 has no direction when its length is 0."""
        if self.sync_speed == 0.0:
            raise ValueError(
                "PointParams has no sync speed to keep; use set_sync(speed, direction)"
            )
        return self.set_sync(self.sync_speed, direction)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class ArmParams(Msg):
    """What the arm does on the way to this waypoint and once there.

    - `joint_angles` (rad / m, `WaypointTrajectoryParams.arm_joints` order): the arm's joint target
      here, when a planner resolved it; `None` = IK decides.
    - `duration` (s): time to get here from the previous waypoint; `None` = the limits decide.
      `sleep_sec` (s): wait here before moving on.
    - `max_speed` (m/s): the tool's speed cap on the segment ending here; `None` = the action's.
    - `joint_limits`: tighter limits on the segment ending here (a slow, careful descent); `None`
      = the trajectory's `arm_limits`. bam_msgs ArmParams.joint_limits.
    - `tol`: `PathTolerance`, how far the arm may stray on the segment ending here and on arrival.
    - `joint_impedance`: `JointImpedance`, the PD gain scales on that segment (soft on the close).

    No start / travel / end velocities. WHY (Zach, 2026-12-05): Ruckig solves those
    time-optimally; add them when a producer needs them. The moving target's sync is the point's,
    not the arm's: `WaypointParams.point`.
    """

    joint_angles: tuple[float, ...] | None = None
    duration: float | None = None
    sleep_sec: float = 0.0
    max_speed: float | None = None
    joint_limits: JointLimits | None = None
    tol: PathTolerance = field(default_factory=PathTolerance)
    joint_impedance: JointImpedance = field(default_factory=JointImpedance)

    def __post_init__(self) -> None:
        owner = "ArmParams"
        set_field(self, "joint_angles", _joint_angles(owner, self.joint_angles))
        if self.duration is not None:
            set_field(self, "duration", positive(owner, "duration", self.duration))
        set_field(
            self, "sleep_sec", non_negative(owner, "sleep_sec", self.sleep_sec, allow_none=False)
        )
        if self.max_speed is not None:
            set_field(self, "max_speed", positive(owner, "max_speed", self.max_speed))
        if self.joint_limits is not None:
            expect_type(f"{owner}.joint_limits", self.joint_limits, JointLimits)
        expect_type(f"{owner}.tol", self.tol, PathTolerance)
        expect_type(f"{owner}.joint_impedance", self.joint_impedance, JointImpedance)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class HandParams(Msg):
    """What the hand does by this waypoint.

    - `width` (m): the jaw gap to have reached here; `None` keeps the previous one.
    - `max_effort` (N): caps the jaws on the way (a gentle close); `None` = default.
    - `joint_angles` (`WaypointTrajectoryParams.hand_joints` order): the hand's joint target, for a
      hand a width cannot describe (the five-bar's crab claw, a dexterous hand); `None` = from
      `width`.
    - `joint_limits`: tighter limits for the hand on the segment ending here.
    - `grasp`: the `GraspParams` this waypoint's close (or pre-grasp opening) is for - the item's
      width, the open width, the effort and the held tolerance; `None` = no grasp here.
    """

    width: float | None = None
    max_effort: float | None = None
    joint_angles: tuple[float, ...] | None = None
    joint_limits: JointLimits | None = None
    grasp: GraspParams | None = None

    def __post_init__(self) -> None:
        owner = "HandParams"
        set_field(self, "width", non_negative(owner, "width", self.width))
        if self.max_effort is not None:
            set_field(self, "max_effort", positive(owner, "max_effort", self.max_effort))
        set_field(self, "joint_angles", _joint_angles(owner, self.joint_angles))
        if self.joint_limits is not None:
            expect_type(f"{owner}.joint_limits", self.joint_limits, JointLimits)
        if self.grasp is not None:
            expect_type(f"{owner}.grasp", self.grasp, GraspParams)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class WaypointParams(Msg):
    """Everything attached to one waypoint, nested by what it drives.

    - `label`: the human-readable name, any string, unique within its trajectory; `type`: what it
      means, a `WaypointType` (tools key on ``close``, ``ready``...), `None` when it is no phase.
      WHY both (Zach, 2026-12-05): "the label is the human-readable thing, the type is the semantic
      meaning, and we should probably have an enum for the type so you choose from a predefined set."
    - `point`: `PointParams`, how the waypoint itself moves (a target on a conveyor).
    - `arm` / `hand` / `path`: `ArmParams`, `HandParams`, `PathParams`.
    """

    label: str
    type: WaypointType | None = None
    point: PointParams = field(default_factory=PointParams)
    arm: ArmParams = field(default_factory=ArmParams)
    hand: HandParams = field(default_factory=HandParams)
    path: PathParams = field(default_factory=PathParams)

    def __post_init__(self) -> None:
        set_field(self, "label", str(self.label))
        if not self.label:
            raise ValueError("WaypointParams.label cannot be empty")
        if self.type is not None:
            if self.type not in WAYPOINT_TYPES:
                raise ValueError(
                    f"waypoint {self.label!r}: type {self.type!r} is not one of {WAYPOINT_TYPES}"
                )
            set_field(self, "type", WaypointType(self.type))
        expect_type(f"waypoint {self.label!r}.point", self.point, PointParams)
        expect_type(f"waypoint {self.label!r}.arm", self.arm, ArmParams)
        expect_type(f"waypoint {self.label!r}.hand", self.hand, HandParams)
        expect_type(f"waypoint {self.label!r}.path", self.path, PathParams)


@dataclass(frozen=True, eq=False, repr=False)
class Waypoint(Msg):
    """A tool pose to pass through, and its `WaypointParams`."""

    pose: PoseStamped
    params: WaypointParams

    def __post_init__(self) -> None:
        expect_type("Waypoint.pose", self.pose, PoseStamped)
        expect_type("Waypoint.params", self.params, WaypointParams)

    @property
    def label(self) -> str:
        return self.params.label

    @property
    def type(self) -> WaypointType | None:
        return self.params.type


# ── the whole trajectory ─────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class WaypointTrajectoryParams(Msg):
    """What holds for every waypoint (bam_msgs' WaypointContext).

    - `tool_frame`: the frame the waypoints place (``tcp``).
    - `start_state`: the arm + hand state the plan starts from; `None` = the generator reads it.
    - `arm_joints` / `hand_joints`: which joints carry it out, in the order every `joint_angles`
      and `joint_limits` uses.
    - `cartesian_limits`, `arm_limits`, `hand_limits`: limits for the whole motion (a waypoint's
      own `joint_limits` may only tighten them).
    - `sync_target`: the label of the waypoint a moving target is caught at, when any waypoint has a
      `point.sync_velocity`; `None` = the one of type ``close``, if there is exactly one.
    """

    tool_frame: str = "tcp"
    start_state: JointState | None = None
    arm_joints: tuple[str, ...] = ()
    hand_joints: tuple[str, ...] = ()
    cartesian_limits: CartesianLimits | None = None
    arm_limits: JointLimits | None = None
    hand_limits: JointLimits | None = None
    sync_target: str | None = None

    def __post_init__(self) -> None:
        set_field(self, "tool_frame", str(self.tool_frame))
        set_field(self, "arm_joints", tuple(str(j) for j in self.arm_joints))
        set_field(self, "hand_joints", tuple(str(j) for j in self.hand_joints))
        joints = self.arm_joints + self.hand_joints
        if len(set(joints)) != len(joints):
            raise ValueError(f"WaypointTrajectoryParams names a joint twice: {joints}")
        for side, limits, expected in (
            ("arm", self.arm_limits, self.arm_joints),
            ("hand", self.hand_limits, self.hand_joints),
        ):
            if limits is not None and expected and limits.joint_names != expected:
                raise ValueError(
                    f"{side}_limits is for {limits.joint_names}, {side}_joints is {expected}"
                )
        if self.sync_target is not None:
            set_field(self, "sync_target", str(self.sync_target))


@dataclass(frozen=True, eq=False, repr=False)
class WaypointTrajectory(Msg):
    """`waypoints` in order, all in one frame, plus the `params` that hold for all of them."""

    waypoints: tuple[Waypoint, ...]
    params: WaypointTrajectoryParams = field(default_factory=WaypointTrajectoryParams)

    def __post_init__(self) -> None:
        set_field(self, "waypoints", tuple(self.waypoints))
        expect_type("WaypointTrajectory.params", self.params, WaypointTrajectoryParams)
        if not self.waypoints:
            raise ValueError("WaypointTrajectory needs at least one waypoint")
        for waypoint in self.waypoints:
            expect_type("WaypointTrajectory.waypoints[]", waypoint, Waypoint)
        labels = [w.label for w in self.waypoints]
        duplicates = sorted({n for n in labels if labels.count(n) > 1})
        if duplicates:
            raise ValueError(f"WaypointTrajectory has duplicate waypoint labels: {duplicates}")
        # WHY one frame (bam_msgs v3): "all points should be for the same frame ID no?"
        frames = sorted({w.pose.header.frame_id for w in self.waypoints})
        if len(frames) > 1:
            raise ValueError(f"WaypointTrajectory waypoints are in several frames: {frames}")
        if self.waypoints[-1].params.path.blend_radius != 0.0:
            raise ValueError(
                f"the last waypoint {labels[-1]!r} cannot be blended (blend_radius must be 0)"
            )
        p = self.params
        for w in self.waypoints:
            for side, angles, joints, limits in (
                ("arm", w.params.arm.joint_angles, p.arm_joints, w.params.arm.joint_limits),
                ("hand", w.params.hand.joint_angles, p.hand_joints, w.params.hand.joint_limits),
            ):
                if joints and angles is not None and len(angles) != len(joints):
                    raise ValueError(
                        f"waypoint {w.label!r} has {len(angles)} {side} joint angles, "
                        f"{side}_joints is {joints}"
                    )
                if limits is not None and joints and limits.joint_names != joints:
                    raise ValueError(
                        f"waypoint {w.label!r}: {side}.joint_limits is for {limits.joint_names}, "
                        f"{side}_joints is {joints}"
                    )
            impedance = w.params.arm.joint_impedance
            for name in ("kp_scale", "kd_scale"):
                scales = getattr(impedance, name)
                if scales and p.arm_joints and len(scales) != len(p.arm_joints):
                    raise ValueError(
                        f"waypoint {w.label!r}: arm.joint_impedance.{name} has {len(scales)} "
                        f"scales, arm_joints is {p.arm_joints}"
                    )
        if p.sync_target is not None and p.sync_target not in labels:
            raise ValueError(f"sync_target {p.sync_target!r} is not a waypoint: {labels}")

    # ── reading it ──

    def __len__(self) -> int:
        return len(self.waypoints)

    def __iter__(self) -> Iterator[Waypoint]:
        return iter(self.waypoints)

    def __getitem__(self, key: int | str) -> Waypoint:
        """A waypoint by position or by label."""
        if isinstance(key, str):
            return self.waypoints[self.index_of(key)]
        return self.waypoints[key]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(w.label for w in self.waypoints)

    @property
    def frame_id(self) -> str:
        """The frame every waypoint is in."""
        return self.waypoints[0].pose.header.frame_id

    def index_of(self, label: str) -> int:
        try:
            return self.labels.index(label)
        except ValueError:
            raise KeyError(f"no waypoint labelled {label!r}; waypoints: {self.labels}") from None

    def of_type(self, waypoint_type: WaypointType | str) -> tuple[Waypoint, ...]:
        """Every waypoint of `waypoint_type`, in order."""
        if waypoint_type not in WAYPOINT_TYPES:
            raise ValueError(f"{waypoint_type!r} is not one of {WAYPOINT_TYPES}")
        return tuple(w for w in self.waypoints if w.type == waypoint_type)

    def to_path(self) -> Path:
        """Just the poses, in order: a `Path` (nav_msgs/Path) any pose viewer draws."""
        first = self.waypoints[0].pose.header
        return Path(
            header=Header(stamp=first.stamp, frame_id=self.frame_id),
            poses=tuple(w.pose for w in self.waypoints),
        )

    @property
    def is_sync_required(self) -> bool:
        """True when any waypoint rides on a moving target."""
        return any(w.params.point.sync_velocity is not None for w in self.waypoints)

    def sync_target_index(self) -> int | None:
        """Where a moving target is caught: `params.sync_target`, else the single ``close``."""
        if self.params.sync_target is not None:
            return self.index_of(self.params.sync_target)
        closes = [i for i, w in enumerate(self.waypoints) if w.type == WaypointType.CLOSE]
        return closes[0] if len(closes) == 1 else None

    def joint_angles(self) -> tuple[tuple[float, ...] | None, ...]:
        """Per waypoint, arm then hand joint angles (bam_msgs get_waypoint_joint_angles); `None`
        where the arm's are unknown. A hand without angles adds nothing."""
        return tuple(
            None
            if w.params.arm.joint_angles is None
            else w.params.arm.joint_angles + (w.params.hand.joint_angles or ())
            for w in self.waypoints
        )

    # ── the old flat message ──

    def to_action(self) -> Any:
        """The same request as a flat `robot_msgs.manipulation.WaypointAction`, for consumers that
        have not moved yet. Refuses what the flat message cannot hold (per-waypoint joint limits,
        hand joint angles without arm ones, waypoints with different stamps)."""
        from robot_msgs.manipulation.waypoint_action import action_from_trajectory

        return action_from_trajectory(self)
