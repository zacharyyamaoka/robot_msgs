# robot_msgs

A cohesive domain model for robot data: the standard message types — ROS's `geometry_msgs`,
`sensor_msgs`, `trajectory_msgs`, `vision_msgs` — as frozen Python dataclasses, **with the
functions that move between them**. Offsetting a pose, interpolating a trajectory, projecting a
point, turning a depth image into a cloud: first-class methods, not separate libraries.

- **ROS's shape, not ROS.** Same packages and field names (the ROS docs are our docs), no ROS
  install, no codegen. ROS 2 messages and bags are an export (`robot_msgs.ros`).
- **Immutable values over compact numpy storage.** Every message is frozen; its arrays are
  read-only, so slices, rows and columns are free views.
- **Runtime dependencies: numpy and the stdlib-only `dataclass-values` (`Value`/`Space`).** Plots (`[viz]`), the Rerun viewer (`[rerun]`) and ROS export (`[ros]`) are extras.

**Landing page: [robotmsgs.com](https://robotmsgs.com)**

## Look at any message: `.show()` and `.plot()`

```python
traj.show()                       # the Rerun viewer, with a dashboard for this type
traj.plot().savefig("joints.png") # a matplotlib figure, for reports

from robot_msgs.viz.rerun import show, save
show(target=planned, real=measured, tool=tool_path)   # one plot per joint, one line per name
save("pick.rrd", target=planned, real=measured)       # open later with `rerun pick.rrd`
```

`.show()` needs `pip install 'robot-msgs[rerun]'`; `.plot()` needs `[viz]`. Every message type
has both; the core never imports either.

### A JointTrajectory as its robot: `robot=`

```python
traj.show(robot="ur5e.urdf")                              # the arm, from the robot's own URDF
traj.show(robot="ur5e.urdf", tool=tcp)                    # tcp: the tool's PoseTrajectory
save("plan.rrd", plan=traj, robot="ur5e.urdf", tool=tcp)  # ghosts=False for a web bundle of many
```

The page is split in half. On the left, always: the URDF arm moving on the time bar (Rerun's own
URDF loader), faint copies at its start (blue) and end (orange) poses, and the tool's path, solid
up to the playhead and faint after it. On the right, tabs: **q**, **qd**, **qdd**, **qddd** (a
plot per joint in degrees with its limit lines; the title gives its travel and distance to the
limit, or its peak and % of limit; qddd is the slope of qdd), **q / qd / qdd** (each joint's three
as % of its own limits under a table of the values at the playhead) and **TCP** (position,
roll / pitch / yaw, speed, angular speed). It opens paused at t = 0, on q; play loops.

- `robot` is a URDF path; robot_msgs gains no dependency (Rerun's `rerun.urdf` reads it). The
  trajectory's joint names must be URDF joints. Revolute joints are shown in degrees, prismatic
  ones in metres; the message itself stays SI.
- Limits: the message's `JointLimits` first, else the URDF's (position, velocity).
- `tool`'s `header.frame_id` names a URDF link (empty = the root link). Without `tool`, the tool
  is the URDF's last moving link, by forward kinematics.
- A tab whose data the message lacks is left out (no velocities: no qd, qdd, qddd).
- Every sample is a dot: each joint, jerk and TCP plot draws one per sample over its line (they
  come apart as you zoom in), and the tool path has them as `/world/<name>/tool/samples`. Hide
  the 3D ones with that entity's eye in the blueprint panel; in a plot, select the series and
  remove SeriesPoints under Selection › Visualizers (**+** › SeriesPoints puts them back).
- `log(traj, name, recording=rec, robot=…, tool=…)` composes into your own recording, and
  `robot_blueprint(traj, name, robot=…)` is its layout. Without `robot=`, nothing changes.
- No URDF? `log_joint_tabs(traj, name, recording=rec)` logs the same right-hand tabs (q, qd, qdd,
  qddd, q / qd / qdd; every joint read as revolute) and `joint_tabs_blueprint(traj, name)` lays
  them out at full width. robot_msg_viz's JointTrajectory view uses them.

## Save and load: `state.save("arm")`

```python
state = RobotState(components={"bt": BTState(tree_id="Bringup"), "joints": joints})
state.save("arm")                          # arm.npz: compact, arrays raw, no pickle
state = RobotState.load("arm")             # TypeError if arm.npz holds another type
bt.save("bt.json")                         # .json: human-readable, arrays inline
robot_msgs.save({"config": config, "state": state, "history": states}, "step.npz")
step = robot_msgs.load("step.npz")         # the same dict, list and tuple back
```

The suffix picks the encoding: `.json` readable, `.npz` compact, anything else gets `.npz`
appended (numpy.savez's rule). Every write is atomic (temporary file, then `os.replace`), so a
crash mid-save keeps the old file. A bundle is any list, tuple or dict of messages, nested as deep
as you like. `RobotState` and `RobotConfig` hold named component messages (`state["joints"]`,
`state.with_components(joints=measured)`); `BTState` is a behaviour tree's statuses, blackboard,
tick and clock.

## A trajectory is one entity with many views

```python
import numpy as np

from robot_msgs.geometry import Pose
from robot_msgs.trajectory import JointTrajectory

t = np.linspace(0.0, 2.0, 201)
traj = JointTrajectory(
    t=t,
    joint_names=("shoulder", "elbow"),
    positions=np.stack([np.sin(t), np.cos(t)], axis=1),
).with_derivatives()

print(traj)                                 # a summary, never 400 numbers
print(traj.positions.shape)                 # batch view, no copy
print(traj[100])                            # one point
print(traj.at(0.123).positions)             # interpolated at any time
for point in traj[:2]:                      # slices are views too
    print(point.t, point.positions)
print(traj.joint("elbow").joint_names)      # one joint, still a JointTrajectory
print(traj.resample(dt=0.5).t)              # onto a fixed grid

grasp = Pose.from_xyz_rpy(0.5, 0.0, 0.2, np.pi, 0.0, 0.0)  # tool pointing down
pregrasp = grasp.shifted(dz=-0.10, local=True)              # back off along the tool
print(pregrasp.position)
```

```text
JointTrajectory(N=201, t=[0 … 2] s, joint_names=('shoulder', 'elbow'), positions=float64[201×2], velocities=float64[201×2], accelerations=float64[201×2])
(201, 2)
JointTrajectoryPoint(t=1.0, positions=[0.8415, 0.5403], velocities=[ 0.5403, -0.8415], accelerations=[-0.8414, -0.5403])
[0.12268879 0.99243461]
0.0 [0. 1.]
0.01 [0.00999983 0.99995   ]
('elbow',)
[0.  0.5 1.  1.5 2. ]
Point(x=0.5, y=1.2246467991473533e-17, z=0.30000000000000004)
```

`JointTrajectory` and `PoseTrajectory` subclass the domain-free `Trajectory` (samples at strictly
increasing times). Anything else you want to send along rides as `channels`
(`traj.with_channel("kp", kp)`); a new kind of trajectory subclasses `Trajectory` and declares
its `sample()` fields — it gets indexing, interpolation, plotting and serialisation for free.

Context ROS has no field for (an origin, units, provenance) rides `Header.meta`, a frozen
`str → str` mapping that survives every view and file and is dropped on ROS export. A recording
whose stamps repeat or step back is built with
`JointTrajectory.from_samples(..., duplicate_times="drop_later" | "average" | "error")`, which
returns `(trajectory, repair)` and writes the same receipt into `header.meta`; never silently.

## Compare anything a robot records: `compare(reference, measured)`

```python
from robot_msgs.compare import Dataset, Recording, Run, compare, compare_dataset

result = target.compare(real)                  # error = target - real, same type, real's samples
result.metrics["positions/j2"].rms             # ErrorStats: rms mean median max_abs p95_abs final iae …

compare(sim_servos, real_servos)               # ServoStateTrajectory: positions/<j> … fault_mismatch
compare(sim_camera, real_camera)               # ImageTrajectory: pixels, mae, rmse, psnr
compare(sim_scan, real_scan)                   # PointCloud: distance, distance_reverse, chamfer
imu_a.compare(imu_b)                           # two single messages: values only

run = Run(name="pick_0.5", tags={"speed": 0.5}, recordings={
    "target": Recording(streams={"joints": plan}),
    "sim": Recording(streams={"joints": sim_q, "servo_state": sim_servos, "camera": sim_camera}),
    "real": Recording(streams={"joints": real_q, "servo_state": real_servos, "camera": real_camera}),
})
sweep = compare_dataset(Dataset(runs=(run, ...)))  # target→sim, target→real, sim→real, per stream
sweep.rows()                                       # one tidy row per run, pair, stream, metric + tags
sweep.worst("positions/j2")                        # (run, a, b, stream, rms): where to drill in
```

Streams are trajectories: `ServoStateTrajectory`, `ServoCommandTrajectory`, `ImuTrajectory`,
`WrenchTrajectory` and `ImageTrajectory` beside `JointTrajectory` and `PoseTrajectory`, each built
from its message log (`ServoStateTrajectory.from_servo_states(states)`). Rules and every metric
name: [docs/DESIGN.md](docs/DESIGN.md), "Comparing trajectories".

## Joint commands: a recipe the controller checks as it runs

```python
from robot_msgs.control import JointCommandController, JointCommandSequence
from robot_msgs.control.helpers import find_hardstop, hold, move_to, stop_all

recipe = JointCommandSequence(name="home elbow, then park", steps=[
    hold("shoulder", max_effort=12.0),
    find_hardstop("elbow", direction=-1, max_vel=0.3, max_effort=3.0, max_travel=1.2,
                  repeats=3, define=-2.356),          # 3 touches, mean defines; spread > 1 mrad refuses
    move_to("elbow", -1.0, max_vel=1.0, max_effort=8.0),
    stop_all(),
])
jcc = JointCommandController(joint_names)
goal = jcc.submit(recipe, client="homing")
out = jcc.tick(servo_state, dt)      # out.command (ServoCommand with .mode), out.defines, out.log
jcc.result(goal)                      # done | aborted | preempted | stopped | rejected | faulted, + hardstops
```

Helpers are plain functions returning lists of three primitives (`Command`, `Delay`, `Condition`), so
a recipe is data any viewer or language reads. A sequence that ends badly holds where the arm is;
stop and brake are board modes, sent only for a fault, a lost bus or an explicit `stop()`.

Each primitive remembers where it came from in the recipe, as metadata that never changes what runs:
`call` is the helper call as written (`'find_hardstop("elbow", direction=-1, max_vel=0.3, ...)'`,
stamped by every helper), and `helpers.step("Home the elbow", find_hardstop(...), move_by(...))` adds
your own words as `label`. `helpers.outline(recipe)` reads them back as rows of label > call >
primitives, which is what a log or a viewer shows first, with the three primitive kinds one level lower.

`robot_msgs.control.recipe` is the short way to write the same recipe, so every number says what it is.
One vocabulary of keywords (`pos` `by` rad, `vel` rad/s, `max_tau` `ff` `tau` N·m, `tol`, `dir`, `travel`,
`timeout`, `repeats`, `define`; `recipe.signature("move_by")` lists a verb's own), a `Joint` that declares
its defaults once, a `Group` addressed all / a set / one as moteus tview does (`A>`, `11,12>`, `11>`), and
tview-style text lines. Each calls the helper of the same name, so the primitives are identical; only
`call` reads as the step was written.

```python
from robot_msgs.control.recipe import ALL, Group, Joint, deg, script, wait

J1 = Joint("shoulder", max_tau=12, ff=5)            # defaults, declared once
J2 = Joint("elbow", vel=0.5, max_tau=3, id=12)
Arm = Group(J1, J2, name="Arm")

J1.hold()                                            # a keyword left out takes the joint's default
J2.find_hardstop(dir=-1, travel=1.0, define=deg(-135))
J2.move_by(deg(20), max_tau=8)                       # ... and one on the step overrides it
Arm.stop()                                           # ONE Command to every joint; also stop(Arm)
Arm[ALL].limp(); Arm[J1, J2].brake(); Arm[12].hold() # all, a set, or one (by Joint, name or id)
script("""
    Park 20° off the stop:                           # a label for the indented steps under it
        elbow> move_by 20deg max_tau=8
        wait 0.3
    A> stop
""", joints=Arm)
```

## Python or C++ per part: `Language.of(LANGUAGE)`

```python
from robot_msgs.language import Language

LANGUAGE = "python"                                  # THE LINE. Whole stack in C++: "cpp"
# LANGUAGE = {"*": "cpp", "planner": "python"}       # one more entry per part (dotted keys: node paths)
# LANGUAGE = Language("cpp", strict=True)            # refuse to start if a part cannot run C++

language = Language.of(LANGUAGE)
jtc = language.build("jtc", JointTrajectoryController, start_trajectory, config)
plan = language.choose("planner", plan_function).load()
print(language.report(wiring))                       # language: asked cpp; 3 of 7 parts ran C++ ...
(out / "languages.json").write_text(json.dumps(language.rows(wiring), indent=1))
```

A package declares a part's C++ twin in its own `robot-sdk.toml` (`[[implementations]]`: `python`,
then `cpp` or `cpp_arguments`, `parity`, optionally `cpp_available`). Asked "cpp", the twin runs
only when the row exists, a parity test names both sides, the twin has the reference's public names
(read from source) and `cpp_available` says it can run; otherwise the Python reference runs and the
row says why (`strict=True` refuses instead). `robot_msgs.language.problems("my_pkg")` lists every
row that does not count; like_keras finds rows through the `like_keras.implementations` entry point.
Standard library only. Switching a stack, step by step: [docs/language.md](docs/language.md).

## Packages

| Import | Types |
|---|---|
| `robot_msgs.std` | `Header` `ColorRGBA` · a running component's own reports: `LogRecord` `DiagnosticRecord` `Metrics` |
| `robot_msgs.geometry` | `Vector3` `Point` `Quaternion` `Pose` `Pose2D` `Transform` `Twist` `Wrench` `Accel` `Inertia` `PoseStamped` `TransformStamped` · batch maths in `geometry.rotations` (incl. direct `euler_to_matrix` / `matrix_to_euler`) |
| `robot_msgs.sensor` | `JointState` `Image` `CameraInfo` `CameraConfig` (0.37: renamed from `CameraSettings`, as `ServoConfig` / `SwitchConfig` / `CanBusConfig` from their `*Settings`; 0.38 drops those Python names, their old registry names still decode; `color_enabled` / `depth_enabled` say which streams run) `PointCloud` `Imu` `RgbdFrame` (an RGBD camera's read: `color` + registered `depth` Image, header; 0.29, no ROS message) `CameraCommand` (deprecated 0.34: a camera model takes `CameraConfig` and `pose` as two ports; building one warns) |
| `robot_msgs.control` | `ServoState` `ServoCommand` (per-servo `mode`: `SERVO_MODES`) `ServoConfig` (max_effort N.m, max_velocity rad/s, watchdog_timeout s; no ROS message) · routines as data: `JointCommand`, the primitives `Command` `Delay` `Condition` (+ `Record` `Reduce` `FailWhen`, predicates `InCollision` `TravelEnd` `FollowEnded` `Reached` `Settled` `Stall` `EffortStall` `Elapsed`), `JointCommandSequence`; helper functions in `control.helpers` (`find_hardstop` `move_to` `hold` `stop_all` `follow` `wait_until` `at_once` ...); the short way to write them in `control.recipe` (`Joint` `Group` `script`, keywords `pos` `by` `vel` `max_tau` `ff` ...); `JointCommandController` (the one writer to the servos) · the Arm's `JointTable` (joint name -> `Servo`: bus, CAN id, sign, offset; `to_servos` / `to_joints` / `with_zero`) · `HardwareInterface(deployment, backend="sim" \| "real")` (a `HardwareDeployment`: the table + a backend factory per name; `read()` / `write()` joint-named; `Arm` is the deprecated name) · connecting to one robot copy: `HardwareInterface.from_robot_description(rd, <BackendConfig>, config=<robot.RobotConfig>, parameters=<twin values or None>)` (a `BackendConfig` is a frozen config with `build(rd, config, parameters) -> HardwareBackend`, implemented downstream; the `RobotConfig` carries the copy's `name`, component `joints` (its `JointTable`) and `transports` (`Transports`: bus key -> device); `RobotConfig.for_hardware(name, table, {bus: device})`) and `GroundTruth`, the simulator's truth a simulated `ServoState` carries in `truth` (None on real) · mixed hardware programs: `HwCommandSequence` of `HwStep`s (joints, camera `Capture`, `GripperCommand`, `Configure`; since 0.14 a belt `ConveyorCommand` (`run` / `move_by` / `move_to` / `stop`, m and m/s), `WaitFor` named-signal guards (`SignalCondition`, `SignalDelta`; timeout, `fail_when`) and `Emit` triggers, PEP 0002) played by `run_hw_sequence(devices, plan)` → `Recording` (captures with the belt position, `TriggerRecord`s); `Detector(camera, detect)` binds a detector as a signal source · device addresses (0.28, PEP 0004): `DeviceAddress` = `Usb` \| `Ethernet` \| `Can` \| `Serial` (which physical device a driver claims, over any transport); `address_key` / `parse_address_key` (RobotDx's keys: `usb:3564:fef4@1-2`, `can:272813EF/11`, `eth:10.0.0.5:5000#d555.local`, `tty:/dev/ttyACM0`), `matches(pattern, found)` (None = wildcard; since 0.29 `Usb(vid)` with no product id = any product of the vendor, key `usb:38e5:*`); since 0.30 a computer and its own parts: `Host` (`host:bam-gpu`), `Pci` (`pci:0000:01:00.0`, a GPU), `Block` (`block:nvme0n1`, a drive), `NetworkInterface` (`net:enp5s0`), `Hwmon` (`hwmon:it8689/fan2`, a fan header), `Cpu` (`cpu:0`, a package), `Memory` (`memory:0`, a NUMA node) · a CAN adapter's bus (0.31, robot_models' `can_bus` contract): `CanBusStatus` (`state` one of `CAN_BUS_STATES` active / warning / passive / bus_off, tx/rx frame counts, tx/rx error counters (TEC/REC), nominal and data bitrate bit/s, the `adapter`'s `DeviceAddress`; None = not reported) `CanBusConfig` (`nominal_bitrate`, `data_bitrate` bit/s, `fd`, `termination`; None = unsupported); no ROS message · a joint model's physics (0.34, robot_models' inner `joint_model` contract): `JointPhysics` (`inertia_kg_m2`, `damping_nm_s_rad`, `coulomb_nm`, `gravity_nm`, `gravity_bottom_rad`, `armature_kg_m2`; None = unsupported / leave as is); no ROS message (URDF `<dynamics>`) · an on/off switch (0.35, robot_drivers' `switch` outside: a relay-switched light, later a vacuum or air valve): `SwitchCommand` / `SwitchState` (one `name`, `on` a bool, header) `SwitchConfig` (`watchdog_timeout` s, 0 = latched); no ROS message · a servo model's input (0.36, robot_models' inner `servo_model`, PEP 0015): `JointCommand` mode `current` (`q_axis_current` A, optional `d_axis_current` A; `JointCommand.current(joint, q, d)`); no controller drives it (both `JointCommandController`s reject it) |
| `robot_msgs.shape` | `SolidPrimitive` (box, sphere, cylinder, cone, prism: `volume` `inertia` `bounding_box` `contains` `to_mesh`) `Mesh` `Plane` `MeshResource` (a URDF-style file reference; no ROS message) · `fit_plane(points, toward=, trim_sigma=)` → `PlaneFit` (SVD total least squares + one trimmed re-fit: plane, centroid, rms, per-point signed residuals, inliers, `rank` 3 / 2 collinear / 1 coincident, `ok`) |
| `robot_msgs.manipulation` | `GraspPose` `GraspStatus` (a grasp monitor's per-tick belief: `confidence` = P(holding the expected item), `held` = confidence over the publisher's threshold, `state` open / closing / held / empty / lost / too_wide / too_narrow / fault, jaw gap as a fraction of the span, reason, `previous_state` for edges) `GraspExpectation` (its prior: the band of jaw openings the expected item may hold, `from_width(w, below=, above=)`) `IKFailure` + `IKCheckResult` (why an IK solution fails: unreachable, linkage non-closure, near singularity, joint / torque limits, self / scene / unspecified collision, FK round-trip mismatch, ... with offenders and margin) `PlanFailure` + `PlanResult` (a planner's standard refusals, MoveItErrorCodes-aligned, `.moveit` the code) `IKBranchRanking` (an arm's IK order preference: every IK branch with an explicit rank 1..N) `Waypoint` `WaypointAction` `CartesianLimits` `NamedPose` `AllowedCollisionMatrix` · `CollisionScene` of `CollisionElement`s (moveit_msgs PlanningScene / CollisionObject; each element tagged scene / object / self, fixed / moving, rigid / deformable, with a `margin` and a `contact` policy, v1 `avoid`; checked and viewed by robot_collision) |
| `robot_msgs.behavior` | `BTState` (a behaviour tree's node statuses by path, JSON blackboard, tick, clock); its trace as messages for a recorder: `BTStatusChange` (one node's transition: tick, path, status, previous status; BT.CPP's StatusChangeLogger / nav2's BehaviorTreeStatusChange) and `BTBlackboard` (the board, each value as JSON text) |
| `robot_msgs.interaction` | the user as a sensor: `UserRequest` (`TextRequest` `CommandRequest` `TeleopRequest`; sender's `request_id`, `source`, raw `text` always) in, `UserResponse` (`request_id` echoed, `status` received / accepted / refused / running / done / answer) out; streams only, never a blocking call |
| `robot_msgs.data` | data management as intent, no backend: `Channel` `Fidelity` `Retention` (`when_full` fifo / refuse) the always-on ring · `Trigger` (`when`, a `Window` before/after, `budget_per_day`) raising `Event`s · `RecordingRef` (store, key, span: never the bytes) · `Replication` (source → dest, filter, priority, bytes/s) · `RecordingPolicy` all of it in one value · `select_windows(events, policy)` the merged, budgeted windows to keep |
| `robot_msgs.robot` | `RobotState` `RobotConfig` (the whole robot as named component messages; nest freely) |
| `robot_msgs.vision` | `BoundingBox2D` `BoundingBox3D` `ObjectHypothesis` `ObjectHypothesisWithPose` `Detection2D` `Detection2DArray` `Detection3D` `Detection3DArray` |
| `robot_msgs.fiducial` | ArUco / AprilTag / ChArUco: `FiducialDetection` (id, dictionary, 4 corner px) `FiducialPose` (`T_camera_marker` + the other IPPE solution) `FiducialArray` · `FiducialMount` (a marker on a link, board or world) `FiducialMap` `FiducialBoard` (grid / ChArUco → its mounts, OpenCV geometry) · `FiducialTrack` `FiducialTrackArray` (filtered pose, observed or predicted) |
| `robot_msgs.trajectory` | `Trajectory` `JointTrajectory` `PoseTrajectory` (+ points) `Path` `WaypointTrajectory` (`Waypoint(pose, params)`, params nested arm / hand / path; `to_path()`) `JointLimits` (physical / software `position_kind`) `JointLimitViolation` `joint_limit_violations` `concatenate` `TimeRepair` · `ConditionalJointTrajectory` (+ `TrajectoryTrigger` `TrajectoryBranch` `SignalCondition`: triggers and branches as data on a plain JointTrajectory; `flatten()` → plain) · `CompliantJointTrajectory` (a JointTrajectory + per-point, per-joint `stiffness` `damping` `max_effort`, NaN = board default; `gains_at(t)`, `resolve(jacobian)` from a tool-level `tool_stiffness`; `nominal()` → plain) · recorded streams: `ServoStateTrajectory` `ServoCommandTrajectory` `ImuTrajectory` `WrenchTrajectory` `ImageTrajectory` |
| `robot_msgs.compare` | `compare` → `Comparison` (`ErrorStats` per metric) for every stream, single message and point cloud · `check` `aggregate` `goal` `relative_error` `frechet` `estimate_time_offset` · datasets: `Recording` `Run` `Dataset` → `compare_dataset` → `DatasetComparison` |
| `robot_msgs.language` | the language line: `Language` (`of` `choose` `build` `rows` `report`) `Choice` `NoImplementation` · `problems(package)` · `find(python)` (the like_keras entry point); standard library only |
| `robot_msgs.viz` `[viz]` | `plot(msg)` for every type, `animate(*trajectories, path=...)` |
| `robot_msgs.ros` `[ros]` | `to_ros` / `from_ros` (ROS 2 Jazzy via rosbags), `write_bag` / `read_bag` (mcap) |

Every message: `==` and `hash` by value, a short `repr`, `replace(...)`, `to_dict()` /
`from_dict()`, `save(path)` / `load(path)` (`.json` or `.npz`), `save_npz` / `load_npz`, pickling.
A stored key that is not a field is refused with `UnknownFieldsError` (it names the key, the type
and its fields), at any depth, so a renamed or misspelt key never silently reads as the default.
Every decoder takes `unknown="drop"` (ignore such keys) or `unknown="keep"` (hold them:
`robot_msgs.unknown_fields(msg)` shows them and `to_dict` / `save` write them back);
`with robot_msgs.unknown_policy("drop"):` sets it for a block.
`robot_msgs.adopt(array)` hands a numpy array over without a copy (a view of a received buffer).

## Conventions

SI units · quaternions `(x, y, z, w)` (MuJoCo/viser `wxyz` only through `xyzw_to_wxyz`) ·
Euler = ROS roll-pitch-yaw (fixed X, Y, Z) · `a @ b` applies `b` in `a`'s frame ·
`Header.stamp` float seconds, trajectory `t` relative to it · `Header.meta` str → str · absent optional arrays are `None`.
The full contract, what we keep from ROS and what we drop, and how to extend: [docs/DESIGN.md](docs/DESIGN.md).

## Develop

```bash
env -u VIRTUAL_ENV uv run --directory /home/bam/robot_msgs --isolated --extra test python -m pytest -q
```

What one message costs to build, per type (best-of-N µs, CPU and wall, with the load average):

```bash
env -u VIRTUAL_ENV uv run --directory /home/bam/robot_msgs --isolated python benchmarks/construction.py
```

Examples: `examples/tour.py` (above), `examples/ur5e_pick.py` (waypoints → minimum-jerk joint
trajectory → tool pose trajectory through UR5e FK), `examples/gallery.py OUTDIR` (every plot).
