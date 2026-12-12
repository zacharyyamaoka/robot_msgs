"""One representative instance of every message type. The contract tests require full coverage,
so adding a type without adding it here fails the suite."""

import math

import numpy as np

from robot_msgs.behavior import BTBlackboard, BTState, BTStatusChange
from robot_msgs.compare import (
    Dataset,
    JointTolerance,
    PoseTolerance,
    Recording,
    Run,
    Tolerances,
    aggregate,
    check,
    compare,
    compare_dataset,
    error_stats,
    estimate_time_offset,
    goal,
)
from robot_msgs.control import ServoConfig
from robot_msgs.control import Block, Can, Cpu, Ethernet, Host, Hwmon, Memory, NetworkInterface, Pci, Serial, Usb
from robot_msgs.control import CanBusConfig, CanBusStatus, JointPhysics, SwitchCommand, SwitchConfig, SwitchState
from robot_msgs.control import (
    Capture,
    Command,
    Condition,
    Configure,
    Delay,
    EffortStall,
    Elapsed,
    FailWhen,
    FollowEnded,
    GripperCommand,
    GroundTruth,
    HwCommandSequence,
    HwStep,
    InCollision,
    JointCommand,
    JointCommandSequence,
    JointCommandStep,
    JointTable,
    Transports,
    Reached,
    Record,
    Reduce,
    ZeroCrossing,
    Servo,
    ServoCommand,
    ServoState,
    Settled,
    Stall,
    TravelEnd,
)
from robot_msgs.control.excitation import Excitation
from robot_msgs.control.trigger import ConveyorCommand, Emit, SignalDelta, WaitFor
from robot_msgs.control.primitives import Above, Below, Drift, RelaySwitches, Ringing, TrackingError
from robot_msgs.data import (
    Channel,
    Clip,
    Event,
    Query,
    Region,
    TimeRange,
    Fidelity,
    RecordingPolicy,
    RecordingRef,
    Replication,
    Retention,
    Trigger,
    Window,
)
from robot_msgs.fiducial import (
    FiducialArray,
    FiducialBoard,
    FiducialDetection,
    FiducialMap,
    FiducialMount,
    FiducialPose,
    FiducialTrack,
    FiducialTrackArray,
)
from robot_msgs.geometry import (
    Accel,
    Inertia,
    Point,
    Pose,
    Pose2D,
    PoseStamped,
    Quaternion,
    TransformStamped,
    Twist,
    Vector3,
    Wrench,
)
from robot_msgs.interaction import (
    CommandRequest,
    TeleopRequest,
    TextRequest,
    UserRequest,
    UserResponse,
)
from robot_msgs.manipulation import (
    AllowedCollisionMatrix,
    CartesianLimits,
    CollisionElement,
    CollisionScene,
    GraspExpectation,
    GraspPose,
    GraspStatus,
    IKBranchRanking,
    IKCheckResult,
    IKFailure,
    NamedPose,
    PlanFailure,
    PlanResult,
    Waypoint,
    WaypointAction,
)
from robot_msgs.robot import ObservedState, RobotConfig, RobotState
from robot_msgs.sensor import CameraCommand, CameraInfo, CameraConfig, CompressedImage, Image, Imu, JointState, PointCloud, RgbdFrame
from robot_msgs.shape import MeshResource, Plane, SolidPrimitive, fit_plane
from robot_msgs.std import ActivityStatus, ColorRGBA, ComponentStatus, DiagnosticRecord, Header, LifecycleRequest, LogRecord, Metrics
from robot_msgs.trajectory import (
    ArmParams,
    GraspParams,
    GraspTolerance,
    HandParams,
    Path,
    JointImpedance,
    PathParams,
    PathTolerance,
    PointParams,
    WaypointParams,
    WaypointTrajectory,
    WaypointTrajectoryParams,
)
from robot_msgs.trajectory import Waypoint as TrajectoryWaypoint
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    ImageTrajectory,
    ImuTrajectory,
    JointLimits,
    JointTrajectory,
    JointTrajectoryPoint,
    PoseTrajectory,
    PoseTrajectoryPoint,
    ServoCommandTrajectory,
    ServoStateTrajectory,
    SignalCondition,
    Trajectory,
    TrajectoryBranch,
    TrajectoryPoint,
    TrajectoryTrigger,
    WrenchTrajectory,
    joint_limit_violations,
)
from robot_msgs.vision import (
    BoundingBox2D,
    BoundingBox3D,
    Detection2D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesis,
    ObjectHypothesisWithPose,
    Sighting,
)

RNG = np.random.default_rng(3)
HEADER = Header(stamp=1_761_600_000.25, frame_id="camera_color_optical_frame")
POSE = Pose.from_xyz_rpy(0.4, -0.1, 0.25, 0.0, np.pi / 2, 0.3)
NAMES = ("j1", "j2", "j3")
JOINT_TRAJ = JointTrajectory(
    t=np.linspace(0, 1, 11),
    joint_names=NAMES,
    positions=RNG.normal(size=(11, 3)),
    velocities=RNG.normal(size=(11, 3)),
    limits=JointLimits(joint_names=NAMES, max_velocity=[2.0] * 3, max_jerk=[50.0] * 3),
    channels={"kp": np.full((11, 3), 40.0), "mode": np.arange(11) % 3},
    header=Header(stamp=12.0, frame_id="base_link"),
)
# A pick plan: JOINT_TRAJ, a release trigger and an empty-hand regrasp from its 0.5 s state.
EMPTY_HAND = SignalCondition("gripper_width_m", "<", 0.004)
REGRASP = ConditionalJointTrajectory(
    trajectory=JOINT_TRAJ.window(0.5, 1.0),
    triggers=(TrajectoryTrigger(0.2, "clear_view"),),
)
PICK_PLAN = ConditionalJointTrajectory(
    trajectory=JOINT_TRAJ,
    triggers=(TrajectoryTrigger(0.8, "release", {"slot": "bin_a"}),),
    branches=(TrajectoryBranch("regrasp@bottom", 0.5, EMPTY_HAND, REGRASP),),
    header=Header(stamp=12.0, frame_id="base_link"),
)
# ── CompliantJointTrajectory (ruler block, 2026-12-02; tests/test_compliant_joint_trajectory.py) ─────────────
# A touch band on JOINT_TRAJ: per-joint stiffness softened from t = 0.6 s (j3 at its board default throughout),
# damping and a lowered torque cap, plus the planner's intent (soft along the tool's z).
# WHY guarded: this block was written before the type existed, so the rest of the contract suite keeps running
# until it is built; once it is, the dedicated test file fails if the import below ever stops working.
try:
    from robot_msgs.trajectory import CompliantJointTrajectory
except ImportError:  # not built yet
    CompliantJointTrajectory = None
_SOFTEN = np.clip((np.linspace(0, 1, 11) - 0.5) / 0.1, 0.0, 1.0)[:, None]  # 0 -> 1 over 0.5-0.6 s
_TOUCH_STIFFNESS = np.column_stack([40.0 - 28.0 * _SOFTEN[:, 0], 25.0 - 17.5 * _SOFTEN[:, 0], np.full(11, np.nan)])
COMPLIANT_PLAN = (
    None
    if CompliantJointTrajectory is None
    else CompliantJointTrajectory(
        trajectory=JOINT_TRAJ,
        stiffness=_TOUCH_STIFFNESS,
        damping=np.sqrt(_TOUCH_STIFFNESS * 0.05) * 1.4,
        max_effort=np.column_stack([np.full(11, 12.0), 12.0 - 8.0 * _SOFTEN[:, 0], np.full(11, np.nan)]),
        tool_stiffness=np.column_stack([np.full(11, 2000.0), np.full(11, 2000.0), 2000.0 - 1400.0 * _SOFTEN[:, 0]]),
        tool_frame="tool",
        damping_ratio=0.7,
        header=Header(stamp=12.0, frame_id="base_link"),
    )
)
# A physical stop, a software bound and an unstated one, and what JOINT_TRAJ's run does to them.
KIND_LIMITS = JointLimits(
    joint_names=NAMES,
    min_position=[-1.0, -2.0, -np.inf],
    max_position=[1.0, 2.0, np.inf],
    position_kind=("physical", "software", None),
)
LIMIT_VIOLATIONS = joint_limit_violations(JOINT_TRAJ, KIND_LIMITS, quantities=("position",))
POSE_TRAJ = PoseTrajectory.from_poses(
    [0.0, 0.5, 1.0],
    [POSE, POSE @ Pose.from_xyz_rpy(0.1, 0, 0, 0, 0, 0.2), POSE],
    child_frame_id="tool0",
    header=Header(frame_id="base_link"),
).with_derivatives()
TOLERANCES = Tolerances(
    path=(JointTolerance(name="j1", position=0.01), JointTolerance(name="j2", position=0.05)),
    goal=(JointTolerance(name="j1", position=0.01, velocity=0.05),),
    goal_time_tolerance=0.5,
)
OUTCOME = check(JOINT_TRAJ, JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions * 1.1), TOLERANCES)
HYPOTHESIS = ObjectHypothesisWithPose(hypothesis=ObjectHypothesis("bottle", 0.91), pose=POSE)
BOX2D = BoundingBox2D.from_xyxy(10, 20, 110, 220)
BOX3D = BoundingBox3D(center=POSE, size=Vector3(0.07, 0.07, 0.25))
DETECTION2D = Detection2D(header=HEADER, results=(HYPOTHESIS,), bbox=BOX2D, id="7")
DETECTION3D = Detection3D(header=HEADER, results=(HYPOTHESIS,), bbox=BOX3D, id="7")
CAMERA = CameraInfo.from_intrinsics(615.0, 615.0, 320.0, 240.0, 640, 480, header=HEADER)

# The recorded streams: what a driver, an IMU, an F/T sensor and a camera log on sim and on real.
SERVO_STATES = ServoStateTrajectory.from_servo_states(
    [
        ServoState(
            name=NAMES,
            position=[0.1 * k, 0.2, -0.1 * k],
            velocity=[0.1, 0.0, -0.1],
            effort=[0.5, -0.2, 0.1 * k],
            temperature=[31.0 + 0.1 * k, 30.5, 29.0],
            voltage=[24.1, 24.0, 24.1],
            fault=[0, 0, 0 if k < 4 else 2],
            seq=800 + k,
            header=HEADER.replace(stamp=HEADER.stamp + 0.01 * k),
        )
        for k in range(6)
    ]
)
SERVO_COMMANDS = ServoCommandTrajectory.from_servo_commands(
    [
        ServoCommand(
            name=NAMES,
            position=[0.1 * k + 0.01, 0.2, float("nan")],
            velocity=[0.1, 0.0, -0.1],
            stiffness=[30.0, 30.0, 5.0],
            state_stamp=None if k == 0 else HEADER.stamp + 0.01 * k - 0.002,
            mode=None if k < 3 else ("stop", "position", "brake"),
            header=HEADER.replace(stamp=HEADER.stamp + 0.01 * k),
        )
        for k in range(6)
    ]
)
IMU_TRAJ = ImuTrajectory(
    t=np.linspace(0.0, 0.5, 6),
    orientations=[Quaternion.from_euler(0.0, 0.0, 0.1 * k).as_array() for k in range(6)],
    angular_velocities=np.tile([0.0, 0.0, 0.2], (6, 1)),
    linear_accelerations=np.tile([0.0, 0.1, 9.81], (6, 1)),
    header=Header(stamp=12.0, frame_id="imu_link"),
)
WRENCH_TRAJ = WrenchTrajectory(
    t=np.linspace(0.0, 0.5, 6),
    forces=np.column_stack([np.zeros(6), np.zeros(6), np.linspace(-1.0, -9.0, 6)]),
    torques=np.tile([0.05, -0.02, 0.0], (6, 1)),
    channels={"saturated": np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)},
    header=Header(stamp=12.0, frame_id="ft_sensor"),
)
IMAGE_TRAJ = ImageTrajectory(
    t=[0.0, 1 / 30, 2 / 30],
    encoding="rgb8",
    frames=RNG.integers(0, 255, size=(3, 12, 16, 3), dtype=np.uint8),
    channels={"exposure_s": [0.008, 0.008, 0.01]},
    header=HEADER,
)
CLOUD = PointCloud(
    points=RNG.normal(size=(100, 3)).astype(np.float32),
    channels={"rgb": RNG.integers(0, 255, size=(100, 3), dtype=np.uint8)},
    header=HEADER,
)
# A run as sim-to-real records it: the target, then each source's streams under the same names.
RUN = Run(
    name="pick_0.5",
    recordings={
        "target": Recording(streams={"joints": JOINT_TRAJ}),
        "sim": Recording(
            streams={
                "joints": JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions + 0.01),
                "servo_state": SERVO_STATES,
                "imu": IMU_TRAJ,
                "camera": IMAGE_TRAJ,
            },
            header=Header(meta={"engine": "mujoco 3.3"}),
        ),
        "real": Recording(
            streams={
                "joints": JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions - 0.02),
                "servo_state": SERVO_STATES.replace(positions=SERVO_STATES.positions + 0.003),
                "imu": IMU_TRAJ.replace(angular_velocities=IMU_TRAJ.angular_velocities * 1.1),
                "scan": CLOUD,
            },
            header=Header(meta={"rig": "bam_fb_v2"}),
        ),
    },
    tags={"speed": 0.5, "payload_kg": 0.2, "gripper": "claw", "ok": True},
    time_offset_s={"real": 0.0},
    title="pick at half speed",
)
DATASET = Dataset(
    runs=(RUN, RUN.replace(name="pick_1.0", tags={**RUN.tags, "speed": 1.0})),
    title="speed sweep",
)
DATASET_COMPARISON = compare_dataset(DATASET)

L_PRISM = SolidPrimitive.prism(0.4, [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])

FIDUCIAL_DETECTION = FiducialDetection(
    id=7,
    dictionary="DICT_4X4_50",
    corners=[[600.5, 300.25], [680.0, 302.0], [678.5, 381.0], [598.0, 379.5]],
    marker_length=0.0275,
    decision_margin=41.5,
    hamming=0,
).with_corner_sigma(0.3)
FIDUCIAL_POSE = FiducialPose.from_candidates(
    7, "DICT_4X4_50", [POSE, Pose.from_xyz_rpy(0.4, -0.1, 0.25, 0.0, 0.0, 0.0)], [0.42, 0.61]
).replace(covariance=np.diag([1e-6, 1e-6, 4e-6, 1e-4, 1e-4, 1e-5]))
FIDUCIAL_MOUNT = FiducialMount(
    id=7,
    dictionary="DICT_4X4_50",
    marker_length=0.0275,
    pose=Pose.from_xyz_rpy(0.0, 0.03, 0.05, np.pi / 2, 0.0, 0.0),
    covariance=np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4]),
    header=Header(frame_id="link_6", meta={"source": "cad"}),
)
FIDUCIAL_BOARD = FiducialBoard(
    layout="charuco",
    dictionary="DICT_4X4_50",
    cols=3,
    rows=3,
    marker_length=0.017,
    square_length=0.023,
    header=Header(frame_id="wrist_board"),
)

BT_STATE = BTState(
    tree_id="Bringup",
    node_status={"Bringup/Sequence": "RUNNING", "Bringup/Sequence/Home": "SUCCESS",
                 "Bringup/Sequence/WarmUp": "RUNNING", "Bringup/Sequence/Pick": "IDLE"},
    blackboard={"homed": True, "warmed_up": False, "last_active_s": 1795828140.4,
                "bins": ["paper", "plastic"], "limits": {"speed": 0.5, "tool": None}},
    tick=42,
    clock_s=12.5,
    header=HEADER,
)  # fmt: skip
BT_STATUS_CHANGE = BTStatusChange(
    tree_id="Bringup", tick=42, node="WarmUp", path="Bringup/Sequence/WarmUp", kind="action",
    status="RUNNING", previous_status="IDLE", header=HEADER,
)
BT_BLACKBOARD = BTBlackboard.of(
    {"homed": True, "bins": ["paper", "plastic"], "limits": {"speed": 0.5, "tool": None}},
    tree_id="Bringup", tick=42, header=HEADER,
)

DATA_WINDOW = Window(before_s=5.0, after_s=2.0)
DATA_TRIGGER = Trigger(
    id="claw_closed_on_nothing", when="claw.closed and not claw.holding", window=DATA_WINDOW,
    budget_per_day=20,
)
DATA_OFFLOAD = Replication(
    source="cell_edge", dest="office", filter="trigger_id == 'claw_closed_on_nothing'", priority=1,
    max_bytes_per_s=2_000_000,
)
DATA_POLICY = RecordingPolicy(
    channels=(Channel(name="/camera/color", schema="sensor/Image"),
              Channel(name="/joints", schema="sensor/JointState")),
    always=Fidelity(rate_hz=2.0, image_rate_hz=0.2, compression="zstd"),
    ring=Retention(max_bytes=8_000_000_000, max_age_s=300.0, when_full="fifo"),
    triggers=(DATA_TRIGGER,),
    offload=(DATA_OFFLOAD,),
)  # fmt: skip

EXAMPLES = [
    BT_STATE,
    BT_STATUS_CHANGE,
    BT_BLACKBOARD,
    DATA_POLICY.channels[0],
    DATA_POLICY.always,
    DATA_POLICY.ring,
    DATA_WINDOW,
    DATA_TRIGGER,
    Event(trigger_id="claw_closed_on_nothing", start=1_761_600_100.0, end=1_761_600_100.5,
          labels=(("item", "vial"), ("cell", "pilot"))),
    RecordingRef(store="cell_edge", key="window/1761600095-1761600102.5", start=1_761_600_095.0,
                 end=1_761_600_102.5),
    TimeRange(start=1_761_600_095.0, end=1_761_600_102.5),
    Region(frame="cell", center=(0.5, -0.2, 0.0), radius_m=0.1),
    Query(event="claw_closed_on_nothing", where="labels['item'] == 'vial' and values['force_n'] > 2",
          pad=DATA_WINDOW, time=TimeRange(1_761_600_000.0, 1_761_686_400.0), robot="bam_arm_1",
          tags=(("suite", "pilot"),), region=Region(frame="cell", center=(0.5, -0.2, 0.0), radius_m=0.1),
          topics=("/joints/q",), fidelity="full", sample=0.5, seed=3, include=("streams", "media")),
    Clip(run_id="20261130T194201Z-pick-a3f9", start=1_761_600_095.0, end=1_761_600_102.5,
         event=Event(trigger_id="claw_closed_on_nothing", start=1_761_600_100.0, end=1_761_600_100.5,
                     labels=(("item", "vial"),), values=(("force_n", 3.5),)),
         availability="here", gaps=((TimeRange(1_761_600_101.0, 1_761_600_102.5), "retired"),)),
    DATA_OFFLOAD,
    DATA_POLICY,
    UserRequest(header=HEADER, request_id="zach-1", source="zach", text="hello"),
    TextRequest(header=HEADER, request_id="zach-2", source="zach", text="please go home"),
    CommandRequest(header=HEADER, request_id="sdk-3", source="goal_owner_agent", text="/jog 0.7",
                   verb="jog", args=(0.7,)),
    TeleopRequest(header=HEADER, request_id="zach-4", source="zach", text="/jog 40",
                  name=("pendulum",), velocity=[0.6981317007977318]),
    UserResponse(header=HEADER, request_id="zach-2", status="accepted", text="home"),
    RobotState(
        components={
            "bt": BT_STATE,
            "joints": JointState(name=("j1", "j2"), position=[0.1, -1.2], velocity=[0.0, 0.3]),
        },
        header=HEADER,
    ),
    RobotConfig(components={"camera": CameraConfig(exposure_time=0.01)}),
    ObservedState(
        joints=JointState(name=("j1", "j2"), position=[0.1, -1.2], header=HEADER),
        homed={"j1": True, "j2": False},
        source="joint sample",
    ),
    Sighting(
        items=({"id": "item_1", "centre_arm_base_m": (0.4, -0.1, 0.25)},),
        base_frame="base_link",
        stamp=HEADER.stamp,
        refusals=({"name": "NO_GEOMETRY", "why": "occluded", "id": "item_2"},),
    ),
    Transports(buses={"fdcanusb:272813EF": "/dev/serial/by-id/usb-mjbots_fdcanusb_272813EF-if00"}),
    Usb(0x0483, 0x5740, serial="272813EF", port_path="7-1"),
    Usb(0x38E5),  # 0.29: a vendor-wide pattern, product_id None
    RgbdFrame(
        color=Image(data=np.zeros((2, 3, 3), np.uint8), encoding="rgb8", header=Header(1_761_600_000.0, "camera_color_optical_frame")),
        depth=Image(data=np.array([[0, 412, 1000], [999, 0, 65535]], np.uint16), encoding="16UC1",
                    header=Header(1_761_600_000.0, "camera_color_optical_frame")),
        header=Header(1_761_600_000.0, "camera_color_optical_frame"),
    ),
    Ethernet(host="192.168.1.67", port=47911, mdns="d555-1234.local"),
    Can("272813EF", 11),
    Serial("/dev/serial/by-id/usb-mjbots_fdcanusb_272813EF-if00"),
    # 0.31: a CAN adapter's bus status and settings (robot_models' can_bus contract)
    CanBusStatus(state="warning", tx_error_count=97, rx_error_count=0, nominal_bitrate=1e6, data_bitrate=5e6,
                 adapter=Usb(0x0483, 0x5740, serial="272813EF", port_path="7-1"),
                 header=Header(1_761_600_000.0, "fdcanusb", meta={"lec": "3", "dlec": "7"})),
    CanBusConfig(nominal_bitrate=1e6, data_bitrate=5e6, fd=True, termination=True),
    # 0.32: what a camera model is told for its next frame (robot_models' inner camera_model contract)
    CameraCommand(settings=CameraConfig(exposure_time=0.004, gain=6.0),
                  pose=Pose(position=Point(0.1, 0.0, 0.5), orientation=Quaternion(0.0, 0.0, 0.0, 1.0)),
                  header=Header(1_761_600_000.0, "overhead_optical")),
    # 0.30: a computer and its own parts
    Host("bam-gpu"),
    Pci("0000:01:00.0"),
    Block("nvme0n1"),
    NetworkInterface("enp5s0"),
    Hwmon("it8689", "fan2"),
    Cpu(0),
    Memory(0),
    CameraConfig(
        exposure_time=0.008,
        gain=6.0,
        white_balance=4500.0,
        gamma=1.0,
        auto_exposure=False,
        auto_white_balance=False,
        focus=120.0,
        frame_rate=30.0,
        header=Header(stamp=1_761_600_000.0, frame_id="camera_color_optical_frame"),
    ),
    ServoConfig(
        max_effort=2.0,
        max_velocity=12.5,
        watchdog_timeout=0.1,
        header=Header(stamp=1_761_600_000.0, frame_id="hinge"),
    ),
    FIDUCIAL_DETECTION,
    FIDUCIAL_POSE,
    FiducialArray(header=HEADER, detections=(FIDUCIAL_DETECTION,), poses=(FIDUCIAL_POSE,)),
    FIDUCIAL_MOUNT,
    FiducialMap(mounts=(FIDUCIAL_MOUNT,) + FIDUCIAL_BOARD.mounts().mounts),
    FIDUCIAL_BOARD,
    FiducialTrack(
        id=7,
        dictionary="DICT_4X4_50",
        pose=POSE,
        covariance=np.eye(6) * 1e-6,
        observed=True,
        last_seen=1_761_600_000.25,
        nis=3.2,
    ),
    FiducialTrackArray(
        header=Header(stamp=1_761_600_000.25, frame_id="base_link"),
        tracks=(
            FiducialTrack(
                id=7, dictionary="DICT_4X4_50", pose=POSE, observed=True, last_seen=1_761_600_000.25
            ),
            FiducialTrack(id=8, dictionary="DICT_4X4_50", pose=POSE, last_seen=1_761_599_999.0),
        ),
    ),
    HEADER,
    ColorRGBA(0.5, 0.25, 0.75, 1.0),
    LogRecord(
        header=Header(stamp=1_761_600_000.5),
        path="pick_cell.arm.jtc",
        tick=4812,
        level=30,
        message="input 'state' is 12.0 ms old (limit 5.0 ms)",
    ),
    DiagnosticRecord(
        header=Header(stamp=1_761_600_001.0),
        path="pick_cell.arm.jtc",
        level="warn",
        code="InputStale",
        message="input 'state' is 12.0 ms old (limit 5.0 ms)",
        mode="operational",
        expected_period_s=1.0,
        uptime_s=93.5,
        stale_inputs=("state",),
    ),
    Metrics(
        header=Header(stamp=1_761_600_001.0),
        path="pick_cell.arm.jtc",
        names=("steps", "step_p99_s", "overruns", "input_age_s.state"),
        values=[1000.0, 0.000183, 0.0, float("nan")],
    ),
    Vector3(1.0, -2.0, 0.5),
    Point(0.1, 0.2, 0.3),
    Quaternion.from_euler(0.1, 0.2, 0.3),
    POSE,
    Pose2D(1.0, 2.0, 0.5),
    POSE.as_transform(),
    Twist(Vector3(0.1, 0, 0), Vector3(0, 0, 0.5)),
    Wrench(Vector3(0, 0, -9.81), Vector3(0.1, 0, 0)),
    Accel(Vector3(0, 0, 9.81), Vector3()),
    Inertia(0.75, Vector3(0.0, 0.01, 0.04), 1.2e-3, 1.0e-6, -2.0e-6, 1.1e-3, 3.0e-6, 4.0e-4),
    PoseStamped(HEADER, POSE),
    TransformStamped(HEADER, "tool0", POSE.as_transform()),
    JointState(name=NAMES, position=[0.1, 0.2, 0.3], velocity=[0.0, 0.1, 0.0], header=HEADER),
    ServoState(
        name=NAMES,
        position=[0.1, 0.2, 0.3],
        velocity=[0.0, 0.1, 0.0],
        effort=[0.5, -0.2, 0.0],
        temperature=[31.0, 30.5, 29.0],
        voltage=[24.1, 24.0, 24.1],
        fault=[0, 0, 0],
        seq=812,
        header=HEADER,
    ),
    ServoCommand(
        name=NAMES,
        position=[0.11, 0.21, float("nan")],
        velocity=[0.1, 0.1, 0.2],
        feedforward_effort=[0.4, -0.1, 0.0],
        stiffness=[30.0, 30.0, 5.0],
        damping=[1.0, 1.0, 0.3],
        max_effort=[4.0, 4.0, 2.0],
        state_stamp=HEADER.stamp,
        state_seq=812,
        header=HEADER.replace(stamp=HEADER.stamp + 0.0021),
    ),
    # WHY a second ServoState (2026-11-28): a simulated sample carries the simulator's GroundTruth (None on real)
    ServoState(
        name=NAMES,
        position=[0.12, 0.2, 0.3],
        velocity=[0.0, 0.1, 0.0],
        header=HEADER,
        truth=GroundTruth(
            name=NAMES,
            position=[0.1, 0.2, 0.3],
            velocity=[0.0, 0.1, 0.0],
            effort=[0.5, -0.2, 0.0],
            stop_effort=[0.0, 0.0, -1.5],
            source="mujoco",
            header=HEADER,
        ),
    ),
    GroundTruth(name=NAMES, position=[0.1, 0.2, 0.3], source="mujoco", header=HEADER),
    # WHY a second ServoCommand (0.8): a stop, a brake and a board-default gain/cap round-trip too
    ServoCommand(
        name=NAMES,
        position=[float("nan"), float("nan"), 0.3],
        stiffness=[0.0, 0.0, float("nan")],
        max_effort=[0.0, 0.0, float("nan")],
        mode=("stop", "brake", "position"),
        header=HEADER,
    ),
    # the Arm's joint table (the only place a CAN id or transport key lives)
    JointTable(
        bus="fdcanusb:0607623A",
        joints={
            "j1": Servo(can_id=11),
            "j2": Servo(can_id=12, sign=-1, offset_rad=0.3),
            "c1": Servo(can_id=13, bus="can0", offset_rad=-0.25),
        },
    ),
    Servo(can_id=21, bus="pi3hat:1", sign=-1, offset_rad=1.5),
    JointCommand.to("j2", 1.9, speed=0.3, max_effort=4.0, feedforward_effort=0.5),
    # 0.8: the three primitives, their hooks and predicates (the Joint Command Controller's backend)
    JointCommand.at_velocity("j2", -0.2, max_effort=3.0),
    Command(
        (JointCommand.hold("j2", max_effort=3.0), JointCommand.stop("c1")),
        reduce=Reduce("j2", "touch:j2:home", define=1.9967, tolerance=0.001),
        name="home",
    ),
    Delay(0.5, name="settle"),
    Condition(
        (InCollision("j2"), Elapsed(duration=4.0)),
        mode="any",
        fail=(FailWhen(TravelEnd("j2"), "no contact on j2 within max_travel 1 rad"),),
        timeout=6.0,
        record=Record("j2", "touch:j2:home"),
        name="seek",
    ),
    Condition((FollowEnded(0.01),), name="follow"),
    InCollision("j2", effort=2.5),
    TravelEnd("j2"),
    FollowEnded(),
    Drift("j2", max=0.05),
    Ringing("j2", amplitude=0.02, cycles=3, window=0.5),
    TrackingError(("j2", "c1"), max=0.05, dwell=0.03),
    Above("j2", "temperature", 60.0),
    Below("j2", "voltage", 18.0),
    Excitation(kind="chirp", amplitude=0.4, band=(1.0, 12.0), duration=1.5),
    RelaySwitches("j2", 4),
    Record("j2", "touch:j2:home"),
    Reduce("j2", "touch:j2:verify", verify=True, expected=1.99, tolerance=0.002),
    FailWhen(TravelEnd("c1"), "no contact on c1"),
    ZeroCrossing("hinge", "sweep:up", "sweep:down", define=0.0, saturated=2.91,
                 releases=("released+", "rest+", "released-", "rest-"), agree=0.0087),
    Condition((Settled(joints=("hinge",), speed=0.001, dwell=1.0),), sample=Record("hinge", "sweep:up"), name="sweep up"),
    Capture("inspection"),
    Configure("exposure_us", 3200.0),
    GripperCommand(width=0.02, max_effort=5.0),
    HwStep("camera", Capture("inspection")),
    ConveyorCommand.run(0.04),
    SignalDelta("belt/position_m", 0.6),
    WaitFor(
        (SignalCondition("cam_a_board/corner_fraction", ">=", 0.9),
         SignalCondition("cam_a_board/centre_offset_m", "<=", 0.005)),
        timeout_s=20.0, name="board_in_cam_a", fail_when=(SignalDelta("belt/position_m", 0.6),),
    ),
    Emit("cam_a_done", {"pass": 1}),
    HwCommandSequence(
        devices={"belt": "conveyor", "cam_a": "camera", "cam_a_board": "sensor", "sweep": "trigger"},
        name="charuco conveyor sweep (one camera)",
        steps=(
            HwStep("belt", ConveyorCommand.run(0.04)),
            HwStep("cam_a_board", WaitFor(SignalCondition("cam_a_board/corner_fraction", ">=", 0.9), timeout_s=20.0)),
            HwStep("belt", ConveyorCommand.stop()),
            HwStep("cam_a", Capture("cam_a/fwd/0")),
            HwStep("sweep", Emit("cam_a_done")),
            HwStep("belt", ConveyorCommand.move_by(-0.1, 0.05)),
            HwStep("belt", ConveyorCommand.move_to(0.0, 0.05)),
        ),
    ),
    HwCommandSequence(
        devices={"camera": "camera", "jaw": "gripper"},
        name="inspect and release",
        steps=(
            HwStep("camera", Configure("exposure_us", 3200.0)),
            HwStep("camera", Capture("inspection")),
            HwStep("jaw", GripperCommand(width=0.02, max_effort=5.0)),
        ),
    ),
    JointCommandSequence(
        name="home j2 from primitives",
        max_speed=None,
        steps=(
            Command((JointCommand.move_by("j2", 1.0, speed=0.2, max_effort=3.0),), name="seek"),
            Condition((InCollision("j2"),), record=Record("j2", "t"), name="seek"),
            Command((JointCommand.hold("j2", max_effort=3.0),), reduce=Reduce("j2", "t", define=1.99)),
            Delay(0.2),
        ),
    ),
    Elapsed(duration=3.0),
    Settled(joints=("j2", "c1"), speed=0.01, dwell=0.5),
    Reached(joints=("j2",), tolerance=0.01),
    Stall(joint="c1", lead=0.08),
    EffortStall(joint="j1", effort=9.0),
    JointCommandStep(
        name="define",
        commands=(JointCommand.hold("j2", max_effort=10.0), JointCommand.limp("c1")),
        done_when=(Stall(joint="j2"), Elapsed(duration=5.0)),
        timeout=8.0,
        define_position={"j2": 1.9967},
    ),
    JointCommandSequence(
        name="home",
        joint_names=("j2", "c1"),
        max_speed=3.0,
        steps=(
            JointCommandStep(
                name="settle",
                commands=(JointCommand.limp("j2"), JointCommand.limp("c1")),
                done_when=(
                    Elapsed(duration=3.0),
                    Settled(joints=("j2", "c1"), speed=0.01, dwell=0.5),
                ),
                timeout=10.0,
            ),
            JointCommandStep(
                name="seek stop",
                commands=(
                    JointCommand.move_by("j2", 2.0, speed=0.15, max_effort=8.0),
                    JointCommand.hold("c1", max_effort=6.0),
                ),
                done_when=(Stall(joint="j2"),),
                timeout=30.0,
                define_position={"j2": 1.9967},
            ),
            JointCommandStep(
                name="home",
                commands=(
                    JointCommand.to("j2", 1.9, speed=0.3, max_effort=4.0, feedforward_effort=0.5),
                    JointCommand.hold("c1", max_effort=6.0),
                ),
                done_when=(Reached(joints=("j2",), tolerance=0.01),),
                timeout=20.0,
            ),
        ),
    ),
    GraspPose(
        pose=Pose.from_xyz_rpy(0.42, -0.05, 0.03, math.pi, 0.0, 0.3),
        width=0.012,
        pre_grasp_width=0.06,
        score=0.87,
        object_id="bottle",
        header=HEADER.replace(frame_id="world"),
    ),
    GraspStatus(
        state="held",
        held=True,
        confidence=0.97,
        gap_fraction=0.21,
        reason="holding (jaw held 0.210 of the span short of its target)",
        previous_state="closing",
        header=HEADER,
    ),
    GraspExpectation(
        width_fraction=0.124, lower_fraction=0.109, upper_fraction=0.149, object_id="red_cube"
    ),
    IKBranchRanking(
        axes=("shoulder", "elbow", "wrist"),
        branches=((1, -1, 1), (1, -1, -1), (1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1), (-1, 1, 1), (-1, 1, -1)),
        ranks=(1, 2, 3, 4, 5, 6, 7, 8),
        doc="a UR's 8: shoulder left, elbow up, wrist not flipped first",
    ),
    IKCheckResult(
        failure=IKFailure.JOINT_LIMITS,
        ok=False,
        margin=-0.2,
        threshold=0.0,
        unit="rad",
        joints=("J1",),
        message="J1 -41.46 deg outside [-30, 0]",
    ),
    PlanResult(
        failure=PlanFailure.NO_IK_SOLUTION,
        message="no yaw admits the grasp",
        ik=(
            IKCheckResult(failure=IKFailure.UNREACHABLE, ok=True),
            IKCheckResult(
                failure=IKFailure.SELF_COLLISION,
                ok=False,
                pairs=(("hard_stop_3", "l2"),),
                message="self-collision possible: hard_stop_3/l2",
            ),
        ),
        links=("hard_stop_3", "l2"),
        stage="grasp",
        planning_time=8.3,
        header=HEADER,
    ),
    CartesianLimits(max_linear_velocity=0.5, max_angular_jerk=math.inf),
    AllowedCollisionMatrix.from_pairs(
        ("base_link", "shoulder_link", "upper_arm_link", "forearm_link", "conveyor"),
        [
            ("base_link", "shoulder_link", "Adjacent"),
            ("base_link", "conveyor", "Default"),
            ("shoulder_link", "forearm_link", "Never"),
            ("upper_arm_link", "conveyor"),
        ],
        why="robot_collision fast, 10000 samples, seed 0",
    ),
    CollisionElement(
        id="glove",
        source="object",
        pose=Pose.from_xyz_rpy(0.1, 0.0, 0.62, 0.0, 0.0, 0.4),
        primitives=(SolidPrimitive.box(0.20, 0.10, 0.03),),
        primitive_poses=(Pose.identity(),),
        motion="moving",
        compliance="deformable",
        margin=0.01,
        label="glove",
        why="detector box, 5 mm noise",
    ),
    CollisionScene(
        name="conveyor cell",
        elements=(
            CollisionElement(
                id="floor",
                source="scene",
                planes=(Plane.from_point_normal((0, 0, 0), (0, 0, 1)),),
                plane_poses=(Pose.identity(),),
                label="concrete floor",
            ),
            CollisionElement(
                id="conveyor",
                source="scene",
                pose=Pose.from_xyz_rpy(0.0, 0.0, 0.3, 0, 0, 0),
                primitives=(SolidPrimitive.box(0.55, 2.4, 0.6),),
                primitive_poses=(Pose.identity(),),
                margin=0.005,
            ),
            CollisionElement(
                id="bottle",
                source="object",
                pose=Pose.from_xyz_rpy(0.05, 0.3, 0.7, 0, 0, 0),
                primitives=(SolidPrimitive.cylinder(0.2, 0.04),),
                primitive_poses=(Pose.identity(),),
                motion="moving",
                compliance="deformable",
                margin=0.01,
                label="bottle",
            ),
            CollisionElement(
                id="forearm_link",
                source="self",
                link="forearm_link",
                pose=Pose.from_xyz_rpy(-0.3, 0.0, 1.0, 0, 1.2, 0),
                primitives=(SolidPrimitive.cylinder(0.39, 0.045),),
                primitive_poses=(Pose.identity(),),
                motion="moving",
            ),
        ),
        robot_state=JointState(name=("shoulder", "elbow"), position=[0.1, -1.2]),
        acm=AllowedCollisionMatrix.from_pairs(
            ("floor", "conveyor", "forearm_link"), [("floor", "conveyor", "Adjacent")]
        ),
        why="v1: static scene + detected objects + self at q",
    ),
    NamedPose.from_degrees(
        name="ready",
        group="arm",
        degrees={"joint_1": -12.7, "joint_2": -24.754, "joint_3": 90.0},
        tolerance_deg=3.0,
        why="where the arm waits between picks",
    ),
    NamedPose(
        name="over_bin",
        group="arm",
        joint_names=("joint_1", "joint_2", "joint_3"),
        positions=[0.0, -0.5, 1.2],
        tool_pose=PoseStamped.from_xyz_rpy(0.42, -0.05, 0.40, math.pi, 0.0, 0.0, frame_id="world"),
        tip_link="tcp",
        why="the claw 40 mm over the bin's drop, plumb",
    ),
    Waypoint(
        name="closed_grasp",
        label="close",
        pose=Pose.from_xyz_rpy(0.42, -0.05, 0.03, math.pi, 0.0, 0.3),
        gripper_width=0.012,
        gripper_max_effort=20.0,
        dwell=0.2,
        target_velocity=Vector3(0.1, 0.0, 0.0),
    ),
    WaypointAction(
        tool_frame="tcp_world",
        header=HEADER.replace(frame_id="world"),
        start_state=JointState(
            name=("joint_1", "joint_2", "gripper_joint"),
            position=[0.0, -0.5, 0.03],
            velocity=[0, 0, 0],
        ),
        arm_joints=("joint_1", "joint_2"),
        hand_joints=("gripper_joint",),
        cartesian_limits=CartesianLimits(),
        arm_limits=JointLimits(joint_names=("joint_1", "joint_2"), max_velocity=[2.0, 2.0]),
        sync_target="closed_grasp",
        waypoints=(
            Waypoint(
                name="start", label="start", pose=Pose.from_xyz_rpy(0.3, 0.0, 0.3, math.pi, 0, 0)
            ),
            Waypoint(
                name="pre_grasp",
                label="pre_grasp",
                pose=Pose.from_xyz_rpy(0.42, -0.05, 0.10, math.pi, 0.0, 0.3),
                gripper_width=0.06,
                blend_radius=0.02,
                blend_points=4,
                target_velocity=Vector3(0.1, 0.0, 0.0),
            ),
            Waypoint(
                name="closed_grasp",
                label="close",
                pose=Pose.from_xyz_rpy(0.42, -0.05, 0.03, math.pi, 0.0, 0.3),
                gripper_width=0.012,
                interpolation_points=3,
                duration=0.8,
                target_velocity=Vector3(0.1, 0.0, 0.0),
            ),
            Waypoint(
                name="lift",
                label="lift",
                pose=Pose.from_xyz_rpy(0.42, -0.05, 0.15, math.pi, 0.0, 0.3),
                target_velocity=Vector3(0.1, 0.0, 0.0),
                sync_at_target_time=True,
            ),
        ),
    ),
    Path.from_poses(
        [Pose.from_xyz_rpy(0.3, 0.0, 0.3, math.pi, 0, 0), Pose.from_xyz_rpy(0.42, -0.05, 0.1, math.pi, 0, 0.3)],
        frame_id="world",
    ),
    PathParams(shape="LIN", n_interpolation_points=3, blend_radius=0.02, n_blend_points=4),
    PointParams(sync_velocity=Vector3(0.1, 0.0, 0.0), sync_at_target_time=True),
    PathTolerance(path_tol=0.01, goal_tol=0.001),
    JointImpedance(kp_scale=(1.0, 0.5), kd_scale=(1.0, 0.8)),
    ArmParams(
        joint_angles=(0.1, -0.4),
        duration=0.8,
        sleep_sec=0.2,
        max_speed=0.25,
        joint_limits=JointLimits(joint_names=("joint_1", "joint_2"), max_velocity=[1.0, 1.0]),
        tol=PathTolerance(path_tol=0.01, goal_tol=0.001),
        joint_impedance=JointImpedance(kp_scale=(1.0, 0.5), kd_scale=(1.0, 0.8)),
    ),
    HandParams(width=0.012, max_effort=20.0, joint_angles=(0.22,)),
    GraspTolerance(min_closed_width=0.006, max_closed_width=0.04),
    GraspParams(object_width=0.025, grasp_width=0.04, max_effort=20.0,
                tol=GraspTolerance(min_closed_width=0.006, max_closed_width=0.04), object_id="7.120/0",
                approach_angle=0.5),
    HandParams(width=0.04, grasp=GraspParams.for_item(0.025, object_id="7.120/0")),
    WaypointParams(
        label="closed_grasp",
        type="close",
        point=PointParams(sync_velocity=Vector3(0.1, 0.0, 0.0)),
        arm=ArmParams(sleep_sec=0.2),
        hand=HandParams(width=0.012, max_effort=20.0),
    ),
    TrajectoryWaypoint(
        pose=PoseStamped.from_xyz_rpy(0.42, -0.05, 0.03, math.pi, 0.0, 0.3, frame_id="world"),
        params=WaypointParams(label="closed_grasp", type="close", hand=HandParams(width=0.012)),
    ),
    WaypointTrajectoryParams(
        tool_frame="tcp_world",
        arm_joints=("joint_1", "joint_2"),
        hand_joints=("gripper_joint",),
        cartesian_limits=CartesianLimits(),
        sync_target="closed_grasp",
    ),
    WaypointTrajectory(
        params=WaypointTrajectoryParams(
            tool_frame="tcp_world",
            start_state=JointState(name=("joint_1", "joint_2", "gripper_joint"), position=[0.0, -0.5, 0.03]),
            arm_joints=("joint_1", "joint_2"),
            hand_joints=("gripper_joint",),
            arm_limits=JointLimits(joint_names=("joint_1", "joint_2"), max_velocity=[2.0, 2.0]),
            sync_target="closed_grasp",
        ),
        waypoints=(
            TrajectoryWaypoint(
                pose=PoseStamped.from_xyz_rpy(0.3, 0.0, 0.3, math.pi, 0, 0, frame_id="world"),
                params=WaypointParams(label="start", type="start"),
            ),
            TrajectoryWaypoint(
                pose=PoseStamped.from_xyz_rpy(0.42, -0.05, 0.10, math.pi, 0.0, 0.3, frame_id="world"),
                params=WaypointParams(
                    label="pre_grasp",
                    type="pre_grasp",
                    hand=HandParams(width=0.06),
                    path=PathParams(blend_radius=0.02, n_blend_points=4),
                ),
            ),
            TrajectoryWaypoint(
                pose=PoseStamped.from_xyz_rpy(0.42, -0.05, 0.03, math.pi, 0.0, 0.3, frame_id="world"),
                params=WaypointParams(
                    label="closed_grasp",
                    type="close",
                    point=PointParams(sync_velocity=Vector3(0.1, 0.0, 0.0)),
                    arm=ArmParams(joint_angles=(0.1, -0.4), joint_impedance=JointImpedance(kp_scale=(0.5, 0.5))),
                    hand=HandParams(width=0.012, joint_angles=(0.012,)),
                    path=PathParams(shape="LIN", n_interpolation_points=3),
                ),
            ),
            TrajectoryWaypoint(
                pose=PoseStamped.from_xyz_rpy(0.42, -0.05, 0.15, math.pi, 0.0, 0.3, frame_id="world"),
                params=WaypointParams(label="lift", type="lift", point=PointParams(sync_at_target_time=True)),
            ),
        ),
    ),
    Image.from_array(RNG.integers(0, 255, size=(48, 64, 3), dtype=np.uint8), header=HEADER),
    CAMERA,
    CLOUD,
    Imu(
        orientation=Quaternion(),
        angular_velocity=Vector3(0, 0, 0.1),
        linear_acceleration=Vector3(0, 0, 9.81),
        orientation_covariance=np.eye(3) * 1e-3,
        header=HEADER,
    ),
    BOX2D,
    BOX3D,
    ObjectHypothesis("bottle", 0.91),
    HYPOTHESIS,
    DETECTION2D,
    Detection2DArray(header=HEADER, detections=(DETECTION2D, DETECTION2D.replace(id="8"))),
    DETECTION3D,
    Detection3DArray(header=HEADER, detections=(DETECTION3D,)),
    Trajectory(t=[0.0, 0.1, 0.2], channels={"temperature": [20.0, 20.5, 21.0]}),
    JOINT_TRAJ[4],
    JOINT_TRAJ.limits,
    KIND_LIMITS,
    LIMIT_VIOLATIONS[0],
    JOINT_TRAJ,
    PICK_PLAN,
    PICK_PLAN.branches[0],
    PICK_PLAN.triggers[0],
    EMPTY_HAND,
    POSE_TRAJ[1],
    POSE_TRAJ,
    error_stats([0.002, -0.001, 0.003]),
    compare(JOINT_TRAJ, JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions * 1.1)),
    compare(POSE_TRAJ, POSE_TRAJ.shifted(dz=0.002), time_offset_s=0.0),
    SolidPrimitive.box(0.3, 0.2, 0.5),
    SolidPrimitive.sphere(0.25),
    SolidPrimitive.cylinder(0.6, 0.15),
    SolidPrimitive.cone(0.5, 0.2),
    L_PRISM,
    SolidPrimitive.cone(0.5, 0.2).to_mesh(12),
    Plane.from_point_normal(Point(0.0, 0.0, 0.75), Vector3(0.0, 0.0, 1.0)),
    fit_plane([(0.0, 0.0, 0.10), (0.2, 0.0, 0.1002), (0.0, 0.2, 0.0999), (0.2, 0.2, 0.1001), (0.1, 0.1, 0.1)]),
    MeshResource("package://bam_arm/meshes/link1.stl", scale=Vector3(0.001, 0.001, 0.001)),
    JointTolerance(name="j1", position=0.01, velocity=0.1),
    PoseTolerance(position=0.005, rotation=0.02),
    TOLERANCES,
    OUTCOME.violations[0],
    OUTCOME,
    aggregate(JOINT_TRAJ, [JOINT_TRAJ, JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions + 0.01)]),
    estimate_time_offset(JOINT_TRAJ, JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions * 1.1)),
    goal(JOINT_TRAJ, JOINT_TRAJ.replace(positions=JOINT_TRAJ.positions * 1.1), band=0.05)[
        "positions/j1"
    ],
    Trajectory(t=[0.0], channels={"x": [1.0]})[0],
    SERVO_STATES,
    SERVO_STATES[4],
    SERVO_COMMANDS,
    SERVO_COMMANDS[1],
    IMU_TRAJ,
    IMU_TRAJ[2],
    WRENCH_TRAJ,
    WRENCH_TRAJ[5],
    IMAGE_TRAJ,
    IMAGE_TRAJ[1],
    compare(IMAGE_TRAJ, IMAGE_TRAJ.replace(frames=IMAGE_TRAJ.frames // 2)),
    compare(CLOUD, CLOUD.transformed(POSE.as_transform().replace(rotation=Quaternion()))),
    RUN.recordings["sim"],
    RUN,
    DATASET,
    DATASET_COMPARISON.runs["pick_0.5"],
    DATASET_COMPARISON,
]

if COMPLIANT_PLAN is not None:  # the CompliantJointTrajectory ruler block (see COMPLIANT_PLAN above)
    EXAMPLES.append(COMPLIANT_PLAN)

# 0.34: a joint model's physical parameters (robot_models' inner joint_model contract, PEP 0013 there). WHY appended
# last: test_construction_parity keys catalogue examples by index, so an insert would rename every later example.
EXAMPLES.append(JointPhysics(inertia_kg_m2=0.02, damping_nm_s_rad=0.05, coulomb_nm=0.1, gravity_nm=1.5,
                             gravity_bottom_rad=-1.5707963267948966, header=Header(1_761_600_000.0, "hinge")))

# 0.35: robot_drivers' switch outside (a relay-switched light now; vacuum, air valve later). Appended last, as above.
EXAMPLES.append(SwitchCommand(name=("lamps",), on=True, header=Header(1_761_600_000.0, "hyper_box")))
EXAMPLES.append(SwitchState(name=("lamps",), on=False, header=Header(1_761_600_000.5, "hyper_box")))
EXAMPLES.append(SwitchConfig(watchdog_timeout=10.0, header=Header(1_761_600_000.0, "lamps")))
# a UVC camera's own MJPEG frame (0.39): a JPEG starts FF D8 and ends FF D9
EXAMPLES.append(CompressedImage(data=np.array([0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 0x4A, 0x46, 0x49, 0x46, 0xFF, 0xD9], np.uint8),
                                format="jpeg", header=Header(1_761_600_000.25, "obsbot_optical")))

# a component's place in its three-level machine (0.40): active, operational, homing J2
EXAMPLES.append(ComponentStatus(header=Header(1_761_600_000.0, meta={"joint": "j2"}), path="cell.arm.j2", lifecycle="active",
                                mode="operational", leaf="ready", activity="running", code="homing.j2", message="homing J2, 3 of 5"))

# a behaviour tree asks for one transition by message (0.42): pause J2 through like_keras A88's verbs
EXAMPLES.append(LifecycleRequest(header=Header(1_761_600_000.0), request_id="pick_tree-7", source="pick_tree",
                                 text="deactivate cell.arm.j2", target="cell.arm.j2", verb="deactivate"))

# what a component is doing, on its own port (0.43): running, homing J2
EXAMPLES.append(ActivityStatus(header=Header(1_761_600_000.0, meta={"joint": "j2"}), path="cell.arm.j2", activity="running",
                               code="homing.j2", message="homing J2, 3 of 5"))

assert OUTCOME.violations, "the catalog's Outcome must carry a Violation to exemplify"
assert LIMIT_VIOLATIONS, "the catalog's run must leave KIND_LIMITS somewhere to exemplify"
assert any(type(example) is TrajectoryPoint for example in EXAMPLES)
assert isinstance(JOINT_TRAJ[4], JointTrajectoryPoint) and isinstance(
    POSE_TRAJ[1], PoseTrajectoryPoint
)
