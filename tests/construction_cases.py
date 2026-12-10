"""Message construction parity: a broad sweep of messages built from varied inputs, and what each
one looks like from outside (repr, to_dict JSON, pickle bytes, ROS CDR bytes, array dtypes and
flags, which mutations raise what, which validation errors raise what).

WHY (Zach, 2026-12-10, "why does building messages cost microseconds"): construction was made
cheaper in 0.33.0 without changing behaviour. The fixture `fixtures/construction_parity.json` was
written by the code BEFORE that change (0.32.0, 55da777); `test_construction_parity.py` asserts the
current code reproduces it exactly. Regenerate only for a deliberate behaviour change:

    cd ~/robot_msgs && PYTHONHASHSEED=0 uv run --isolated --extra test python tests/construction_cases.py --write

The generator records each observation under two hash seeds and keeps only those that agree, so a
value whose bytes depend on set order is not compared byte for byte.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import os
import pickle
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "construction_parity.json"


def _read_only(values: Any, dtype: Any = None) -> np.ndarray:
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array


def cases() -> dict[str, Callable[[], Any]]:
    """name -> a zero-argument builder. Builders are called fresh for every observation."""
    from robot_msgs.control import JointCommand, ServoCommand, ServoState
    from robot_msgs.geometry import Point, Pose, Quaternion, Transform, Vector3
    from robot_msgs.sensor import CameraInfo, Image, JointState, RgbdFrame
    from robot_msgs.std import Header
    from robot_msgs.trajectory import JointTrajectory

    owner = JointState(name=("a", "b", "c", "d"), position=[1.0, 2.0, 3.0, 4.0])
    out: dict[str, Callable[[], Any]] = {}

    # ── Header ──
    out["header/default"] = lambda: Header()
    out["header/float"] = lambda: Header(stamp=1_761_600_000.25, frame_id="base")
    out["header/int"] = lambda: Header(stamp=3, frame_id="base")
    out["header/np_float32"] = lambda: Header(stamp=np.float32(1.5))
    out["header/np_int64"] = lambda: Header(stamp=np.int64(7))
    out["header/bool"] = lambda: Header(stamp=True)
    out["header/neg_zero"] = lambda: Header(stamp=-0.0)
    out["header/str_stamp"] = lambda: Header(stamp="2.5")
    out["header/frame_int"] = lambda: Header(frame_id=12)
    out["header/meta_dict"] = lambda: Header(stamp=1.0, meta={"origin": "cell", "units": "m"})
    out["header/meta_frozen"] = lambda: Header(meta=Header(meta={"k": "v"}).meta)
    out["header/positional"] = lambda: Header(2.0, "tool")
    out["header/err_nan"] = lambda: Header(stamp=float("nan"))
    out["header/err_inf"] = lambda: Header(stamp=float("inf"))
    out["header/err_meta_value"] = lambda: Header(meta={"k": 1})
    out["header/err_meta_key"] = lambda: Header(meta={1: "v"})
    out["header/err_stamp_none"] = lambda: Header(stamp=None)
    out["header/err_stamp_text"] = lambda: Header(stamp="soon")
    out["header/now_from_ns"] = lambda: Header.from_ns(1_761_600_000_123_456_789, "cam")
    out["header/time_shifted"] = lambda: Header(stamp=1.0, meta={"a": "b"}).time_shifted(0.5)

    # ── JointState ──
    out["joint_state/one_list"] = lambda: JointState(
        name=["j"], position=[0.0], velocity=[0.0], effort=[0.0]
    )
    out["joint_state/one_position_only"] = lambda: JointState(name=["j"], position=[0.0])
    out["joint_state/tuple_ints"] = lambda: JointState(name=("a", "b"), position=(1, 2))
    out["joint_state/bools"] = lambda: JointState(name=("a", "b"), position=[True, False])
    out["joint_state/float32"] = lambda: JointState(
        name=("a", "b"), position=np.array([0.1, 0.2], dtype=np.float32)
    )
    out["joint_state/int64_array"] = lambda: JointState(name=("a",), position=np.array([3]))
    out["joint_state/float64_writeable"] = lambda: JointState(
        name=("a", "b", "c"), position=np.array([0.1, -0.0, np.nan]), velocity=np.zeros(3)
    )
    out["joint_state/float64_read_only_foreign"] = lambda: JointState(
        name=("a", "b"), position=_read_only([1.0, 2.0])
    )
    out["joint_state/owned_view"] = lambda: JointState(
        name=("b", "c"), position=owner.position[1:3], effort=owner.position[2:4]
    )
    out["joint_state/owned_whole"] = lambda: JointState(
        name=owner.name, position=owner.position, velocity=owner.position
    )
    out["joint_state/np_str_names"] = lambda: JointState(
        name=np.array(["x", "y"]), position=[1.0, 2.0]
    )
    out["joint_state/int_names"] = lambda: JointState(name=(1, 2), position=[1.0, 2.0])
    out["joint_state/empty"] = lambda: JointState(name=(), position=[])
    out["joint_state/header"] = lambda: JointState(
        name=("a",), position=[0.5], header=Header(stamp=12.5, frame_id="arm", meta={"k": "v"})
    )
    out["joint_state/many"] = lambda: JointState(
        name=tuple(f"j{i}" for i in range(12)),
        position=np.linspace(-1, 1, 12),
        velocity=list(range(12)),
        effort=tuple(float(i) / 3 for i in range(12)),
    )
    out["joint_state/select"] = lambda: owner.select(["d", "a"])
    out["joint_state/replace"] = lambda: owner.replace(position=[9.0, 8.0, 7.0, 6.0])
    out["joint_state/err_dup"] = lambda: JointState(
        name=("a", "b", "a", "b"), position=[1, 2, 3, 4]
    )
    out["joint_state/err_len"] = lambda: JointState(name=("a", "b"), position=[1.0])
    out["joint_state/err_len_velocity"] = lambda: JointState(
        name=("a",), position=[1.0], velocity=[1.0, 2.0]
    )
    out["joint_state/err_2d"] = lambda: JointState(name=("a",), position=[[1.0]])
    out["joint_state/err_scalar"] = lambda: JointState(name=("a",), position=0.0)
    out["joint_state/err_text"] = lambda: JointState(name=("a",), position=["x"])
    out["joint_state/err_none_position"] = lambda: JointState(name=("a",), position=None)
    out["joint_state/err_complex"] = lambda: JointState(name=("a",), position=[1j])
    out["joint_state/err_dup_pair"] = lambda: JointState(name=("a", "a"), position=[1, 2])
    out["servo_command/err_dup_pair"] = lambda: ServoCommand(name=("m", "m"), position=[1, 2])
    out["joint_state/err_name_none"] = lambda: JointState(name=None, position=[1.0])
    out["joint_state/name_text"] = lambda: JointState(name="ab", position=[1.0, 2.0])
    out["joint_state/err_missing"] = lambda: JointState(name=("a",))
    out["joint_state/err_positional"] = lambda: JointState(("a",), [1.0])
    out["joint_state/err_unknown"] = lambda: JointState(name=("a",), position=[1.0], speed=[1.0])
    out["joint_state/header_none"] = lambda: JointState(name=("a",), position=[1.0], header=None)
    out["servo_state/err_missing"] = lambda: ServoState(name=("a",))
    out["servo_command/err_unknown"] = lambda: ServoCommand(
        name=("a",), position=[1.0], speed=[1.0]
    )

    # ── JointCommand ──
    out["joint_command/position"] = lambda: JointCommand(
        joint="j", mode="position", position=0.1, speed=1.0, max_effort=2.0
    )
    out["joint_command/ints"] = lambda: JointCommand(
        joint="j", mode="move_by", distance=1, speed=2, max_effort=np.float32(3.0)
    )
    out["joint_command/limp"] = lambda: JointCommand(joint="*", mode="limp")
    out["joint_command/gains"] = lambda: JointCommand(
        joint="j", mode="hold", max_effort=1.0, stiffness=10, damping=0.5
    )
    out["joint_command/err_mode"] = lambda: JointCommand(joint="j", mode="fly")
    out["joint_command/err_speed"] = lambda: JointCommand(
        joint="j", mode="position", position=0.1, speed=0.0, max_effort=2.0
    )

    # ── ServoState / ServoCommand ──
    out["servo_state/one"] = lambda: ServoState(
        name=["m"], position=[0.0], velocity=[0.0], effort=[0.0]
    )
    out["servo_state/full"] = lambda: ServoState(
        name=("m1", "m2"),
        position=np.array([0.1, 0.2]),
        velocity=[1, 2],
        effort=(0.5, 0.25),
        temperature=[30, 31.5],
        voltage=np.array([24.0, 24.1], dtype=np.float32),
        fault=[0, 33],
        seq=np.int64(5),
        header=Header(stamp=10.0),
    )
    out["servo_state/fault_float"] = lambda: ServoState(name=("m",), position=[0.0], fault=[2.0])
    out["servo_state/err_dup"] = lambda: ServoState(name=("m", "m"), position=[0.0, 1.0])
    out["servo_state/err_truth"] = lambda: ServoState(name=("m",), position=[0.0], truth=3)
    out["servo_command/one"] = lambda: ServoCommand(name=["m"], position=[0.0])
    out["servo_command/full"] = lambda: ServoCommand(
        name=("m1", "m2"),
        position=[0.1, np.nan],
        velocity=[0, 1],
        feedforward_effort=(0.1, 0.2),
        stiffness=[10.0, np.nan],
        damping=[1.0, 0.0],
        max_effort=[2.0, 3.0],
        state_stamp=4,
        state_seq=np.int32(3),
        mode=("position", "stop"),
        header=Header(stamp=11.0),
    )
    out["servo_command/err_negative"] = lambda: ServoCommand(
        name=("m",), position=[0.0], stiffness=[-1.0]
    )
    out["servo_command/err_mode"] = lambda: ServoCommand(name=("m",), position=[0.0], mode=("run",))

    # ── Image / RgbdFrame / CameraInfo ──
    def color(dtype: Any = np.uint8) -> np.ndarray:
        return (np.arange(4 * 5 * 3) % 251).astype(dtype).reshape(4, 5, 3)

    out["image/rgb8"] = lambda: Image(data=color(), encoding="rgb8")
    out["image/rgb8_read_only"] = lambda: Image(data=_read_only(color()), encoding="rgb8")
    out["image/mono16"] = lambda: Image(
        data=np.arange(20, dtype=np.uint16).reshape(4, 5), encoding="16UC1"
    )
    out["image/32fc1_list"] = lambda: Image(
        data=[[0.5, 1.0], [1.5, np.nan]], encoding=np.str_("32FC1")
    )
    out["image/from_array"] = lambda: Image.from_array(color())
    out["image/crop"] = lambda: Image(data=color(), encoding="rgb8").crop(1, 1, 3, 2)
    out["image/err_dtype"] = lambda: Image(data=color(np.uint16), encoding="rgb8")
    out["image/err_encoding"] = lambda: Image(data=color(), encoding="rgb9")
    out["image/err_channels"] = lambda: Image(data=color(), encoding="mono8")
    out["image/err_ndim"] = lambda: Image(data=np.zeros(3, dtype=np.uint8), encoding="mono8")
    out["rgbd/frame"] = lambda: RgbdFrame(
        color=Image(data=color(), encoding="rgb8"),
        depth=Image(data=np.full((4, 5), 900, dtype=np.uint16), encoding="16UC1"),
        header=Header(stamp=3.0, frame_id="cam"),
    )
    out["rgbd/err_type"] = lambda: RgbdFrame(color=color(), depth=color())
    out["camera_info/intrinsics"] = lambda: CameraInfo.from_intrinsics(
        615.0, 615.0, 320.0, 240.0, 640, 480
    )
    out["camera_info/lists"] = lambda: CameraInfo(
        width=640,
        height=480,
        k=[[600, 0, 320], [0, 600, 240], [0, 0, 1]],
        d=[0.1, 0.0, 0.0, 0.0, 0.0],
    )
    out["camera_info/err_k"] = lambda: CameraInfo(width=640, height=480, k=[1.0, 2.0])

    # ── geometry ──
    out["pose/xyz_rpy"] = lambda: Pose.from_xyz_rpy(0.4, -0.1, 0.25, 0.0, np.pi / 2, 0.3)
    out["pose/ints"] = lambda: Pose(position=Point(1, 2, 3), orientation=Quaternion(0, 0, 0, 1))
    out["pose/default"] = lambda: Pose()
    out["pose/matrix"] = lambda: Pose.from_matrix(np.eye(4))
    out["pose/err_type"] = lambda: Pose(position=(1, 2, 3))
    out["point/np"] = lambda: Point(np.float32(1.5), np.int64(2), True)
    out["point/err_nan"] = lambda: Point(float("nan"))
    out["vector3/from_array"] = lambda: Vector3.from_array(np.array([1.0, 2.0, 3.0]))
    out["transform/compose"] = (
        lambda: Transform.from_xyz_rpy(1, 0, 0, 0, 0, 0.5) @ Transform.identity()
    )

    # ── trajectories (views must stay views) ──
    def trajectory() -> JointTrajectory:
        t = np.linspace(0.0, 1.0, 6)
        return JointTrajectory(
            joint_names=("a", "b"),
            t=t,
            positions=np.column_stack([t, t**2]),
            velocities=np.column_stack([np.ones(6), 2 * t]),
        )

    out["trajectory/joint"] = trajectory
    out["trajectory/slice"] = lambda: trajectory()[1:4]
    out["trajectory/at"] = lambda: trajectory().at(0.5)
    return out


# ── observation ──────────────────────────────────────────────────────────────


def _arrays(value: Any, path: str = "") -> list[tuple[str, np.ndarray]]:
    from robot_msgs._core import Msg

    found: list[tuple[str, np.ndarray]] = []
    if isinstance(value, np.ndarray):
        found.append((path, value))
    elif isinstance(value, Msg):
        for f in dataclasses.fields(value):
            found += _arrays(getattr(value, f.name), f"{path}.{f.name}" if path else f.name)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            found += _arrays(item, f"{path}[{key!r}]")
    elif isinstance(value, tuple | list):
        for index, item in enumerate(value):
            found += _arrays(item, f"{path}[{index}]")
    return found


def _error(call: Callable[[], Any]) -> list[str] | None:
    try:
        call()
    except Exception as error:  # noqa: BLE001 - the type and message are the observation
        return [type(error).__name__, str(error)]
    return None


def _cdr(msg: Any) -> str | None:
    try:
        from robot_msgs.ros import to_ros
        from robot_msgs.ros.convert import typestore
    except Exception:  # noqa: BLE001 - rosbags is an extra
        return None
    try:
        ros = to_ros(msg)
    except Exception as error:  # noqa: BLE001 - unmapped types are recorded as such
        return f"unmapped:{type(error).__name__}"
    return typestore().serialize_cdr(ros, ros.__msgtype__).hex()


def _compact(text: str) -> str:
    """Long texts are stored by digest, so the fixture stays reviewable."""
    if len(text) <= 1500:
        return text
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}:{len(text)}"


def observe(build: Callable[[], Any]) -> dict[str, Any]:
    """Everything an outside caller can see of one construction."""
    from robot_msgs._core import Msg, to_dict

    try:
        msg = build()
    except Exception as error:  # noqa: BLE001
        return {"error": [type(error).__name__, str(error)]}
    record: dict[str, Any] = {"type": type(msg).__name__}
    if not isinstance(msg, Msg):
        record["value"] = repr(msg)
        return record
    record["repr"] = _compact(repr(msg))
    record["json"] = _compact(json.dumps(to_dict(msg), sort_keys=True, allow_nan=True))
    record["pickle"] = hashlib.sha256(pickle.dumps(msg, protocol=5)).hexdigest()
    record["cdr"] = _cdr(msg)
    record["fields"] = list(vars(msg))
    record["signature"] = str(inspect.signature(type(msg)))
    twin = build()
    # Two messages from the same inputs, pickled together: pickle writes an object it has already
    # written as a reference, so this also pins which objects two messages share.
    record["pickle_pair"] = hashlib.sha256(pickle.dumps([msg, twin], protocol=5)).hexdigest()
    record["equal_to_rebuild"] = msg == twin
    record["hash_equal_to_rebuild"] = hash(msg) == hash(twin)
    record["equal_to_deepcopy"] = msg == copy.deepcopy(msg)
    record["equal_to_unpickled"] = msg == pickle.loads(pickle.dumps(msg))
    record["equal_to_round_trip"] = msg == type(msg).from_dict(to_dict(msg))
    arrays = []
    for path, array in _arrays(msg):
        index = (0,) * array.ndim
        arrays.append(
            {
                "path": path,
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "writeable": bool(array.flags.writeable),
                "c_contiguous": bool(array.flags.c_contiguous),
                "aligned": bool(array.flags.aligned),
                "setitem": _error(lambda a=array, i=index: a.__setitem__(i, a[i]))
                if array.size
                else None,
                "inplace_add": _error(lambda a=array: a.__iadd__(0))
                if array.size and array.dtype.kind in "fiu"
                else None,
            }
        )
    record["arrays"] = arrays
    first = dataclasses.fields(msg)[0].name
    record["setattr"] = _error(lambda: setattr(msg, first, None))
    record["delattr"] = _error(lambda: delattr(msg, first))
    return record


def sharing(build: Callable[[], Any]) -> dict[str, Any] | None:
    """Which message arrays share memory with one another (views kept as views)."""
    try:
        msg = build()
    except Exception:  # noqa: BLE001
        return None
    from robot_msgs._core import Msg

    if not isinstance(msg, Msg):
        return None
    arrays = _arrays(msg)
    return {
        "pairs": [
            [a, b]
            for i, (a, x) in enumerate(arrays)
            for (b, y) in arrays[i + 1 :]
            if np.shares_memory(x, y)
        ]
    }


def input_sharing() -> dict[str, list[bool]]:
    """Whether a message keeps the caller's array (or a view of it) or copies it:
    [same object, shares memory]. WHY: a view of memory robot_msgs froze is kept (O(1) slicing),
    anything a caller could still write is copied, an adopted buffer is kept."""
    import robot_msgs
    from robot_msgs.control import ServoState
    from robot_msgs.sensor import Image, JointState

    owner = JointState(name=("a", "b", "c"), position=[1.0, 2.0, 3.0])
    frame = np.arange(6.0).tobytes()
    column = robot_msgs.adopt(np.frombuffer(frame, dtype=np.float64))
    fresh = robot_msgs.adopt(np.arange(3.0))
    servo = ServoState(name=("a", "b"), position=[1.0, 2.0], velocity=[3.0, 4.0])
    probes: dict[str, tuple[Callable[[], Any], Any]] = {
        "owned_whole": (
            lambda: JointState(name=owner.name, position=owner.position).position,
            owner.position,
        ),
        "owned_slice": (
            lambda: JointState(name=("b",), position=owner.position[1:2]).position,
            owner.position,
        ),
        "owned_reversed": (
            lambda: JointState(name=("c", "b", "a"), position=owner.position[::-1]).position,
            owner.position,
        ),
        "owned_float32_request": (
            lambda: JointState(
                name=("a", "b", "c"), position=owner.position.astype(np.float32)
            ).position,
            owner.position,
        ),
        "adopted_buffer_view": (
            lambda: JointState(name=("a", "b", "c"), position=column.reshape(2, 3)[1]).position,
            column,
        ),
        "adopted_fresh": (lambda: JointState(name=("a", "b", "c"), position=fresh).position, fresh),
        "servo_to_joint_state": (lambda: servo.joint_state().position, servo.position),
        "owned_as_int_dtype": (
            lambda: ServoState(name=("a", "b"), position=[0.0, 0.0], fault=servo.position).fault,
            servo.position,
        ),
    }
    names = ("a", "b")
    probes["joint_state_name_tuple"] = (
        lambda: JointState(name=names, position=[1.0, 2.0]).name,
        names,
    )
    probes["servo_state_name_tuple"] = (
        lambda: ServoState(name=names, position=[1.0, 2.0]).name,
        names,
    )
    out: dict[str, list[bool]] = {}
    for name, (build, source) in probes.items():
        array = build()
        if isinstance(source, tuple):
            out[name] = [array is source, array == source]
            continue
        out[name] = [array is source, bool(np.shares_memory(array, source))]
    # foreign inputs, checked with the input in hand
    mine = np.array([1.0, 2.0])
    theirs = _read_only([1.0, 2.0])
    image_in = _read_only(np.zeros((2, 2), np.uint8))
    for name, source, msg_array in (
        ("foreign_writeable", mine, JointState(name=("a", "b"), position=mine).position),
        ("foreign_read_only", theirs, JointState(name=("a", "b"), position=theirs).position),
        ("image_owned", image_in, Image(data=image_in, encoding="mono8").data),
    ):
        out[name] = [msg_array is source, bool(np.shares_memory(msg_array, source))]
    return out


def catalog_examples() -> list[Any]:
    sys.path.insert(0, str(HERE))
    import catalog

    return list(catalog.EXAMPLES)


def snapshot() -> dict[str, Any]:
    """The fixture body: every sweep case, then every catalogue example."""
    out: dict[str, Any] = {}
    for name, build in cases().items():
        record = observe(build)
        if "error" not in record:
            record["sharing"] = sharing(build)
        out[name] = record
    for index, example in enumerate(catalog_examples()):
        record = observe(lambda e=example: copy.deepcopy(e))
        out[f"catalog/{index:03d}/{type(example).__name__}"] = record
    out["input_sharing"] = input_sharing()
    return out


def _agreeing(first: Any, second: Any) -> Any:
    """Keep what both hash seeds saw identically; mark what differed as unstable."""
    if isinstance(first, dict) and isinstance(second, dict) and first.keys() == second.keys():
        return {key: _agreeing(first[key], second[key]) for key in first}
    if isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        return [_agreeing(a, b) for a, b in zip(first, second, strict=True)]
    return first if first == second else "<unstable across hash seeds>"


def environment() -> dict[str, str]:
    """What byte-level observations depend on besides robot_msgs: pickle and array repr on
    numpy, CDR on rosbags, signatures and built-in error texts on Python."""
    try:
        from importlib.metadata import version

        rosbags = version("rosbags")
    except Exception:  # noqa: BLE001
        rosbags = "absent"
    return {
        "python": ".".join(map(str, sys.version_info[:2])),
        "numpy": np.__version__,
        "rosbags": rosbags,
    }


def write() -> None:
    runs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        result = subprocess.run(
            [sys.executable, __file__, "--dump"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            cwd=HERE.parent,
        )
        runs.append(json.loads(result.stdout))
    body = _agreeing(*runs)
    import robot_msgs

    fixture = {
        "written_by": f"robot_msgs {getattr(robot_msgs, '__version__', '?')}",
        "environment": environment(),
        "cases": body,
    }
    FIXTURE.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE} ({len(body)} cases)")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    if "--dump" in sys.argv:
        print(json.dumps(snapshot(), sort_keys=True))
    elif "--write" in sys.argv:
        write()
    else:
        print(__doc__)
