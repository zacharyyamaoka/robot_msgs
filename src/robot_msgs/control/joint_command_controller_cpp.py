"""JointCommandControllerCpp: the JointCommandController with its tick-path state in C++, the same outside.

`JointCommandControllerCpp(joint_names, slack=..., detector=..., follower=..., fault_policy=...)` is a
`JointCommandController` (a subclass, so robot_msgs' ControllerManager hands it the ServoState and routes its follows)
whose law runs in `cpp/include/robot_msgs/joint_command_controller.hpp` (header-only, the C++ standard library, no
allocation in a tick). tests/test_cpp_parity_jcc.py holds it to the Python law bit for bit after every call.

What lives where. The C++ law owns every number on the tick path: each joint's writer (a run, a send, a latched hold, a
latch, a fault slack), each run's drives, program counter, clock and wait, the dwell timers, anchors and windows of its
Conditions, the guard, the watchdog clear and the reaction to board faults. This adapter owns what is words or Python
objects: it validates and flattens a submitted sequence into rows of numbers once; it mirrors, from the law's ordered
effects buffer, each run's events, records, touches, samples, reasons and results, spelled with the Python law's own
f-strings; and it answers the law's one callback where the Python law calls a Python object: a follower (the reference's
own `_Follow` / `_ExternalFollow`), an excitation's `effort_at`, the contact detector, and a hard-stop or zero-crossing
reduction (the reference's own `_Run._reduce` / `_Run._zero`, run on this adapter's copy of the run's touches and samples).

WHY ctypes and a compile on first use (robot_controllers' JTC twin's pattern): no new dependency, no build backend
change. The first build writes `librobot_msgs_jcc-<hash>.so` to `$ROBOT_MSGS_CACHE`, else `$XDG_CACHE_HOME/robot_msgs`,
else `~/.cache/robot_msgs`, keyed by the sources and flags; `$ROBOT_MSGS_JCC_LIB` points at a library built elsewhere.
The C++ sources sit at the checkout's top (`cpp/`, the robot_sdk layout), so C++ runs from a source checkout (an
editable install); an installed wheel has no `cpp/` and `cpp_available()` says so.

Known limits (written down, not hidden): a state that lacks a joint a step reads gives the law NaN where the Python law
raises KeyError mid-tick; an exception raised inside a follower, detector, excitation or reduction is re-raised after
the law has unwound its tick, so the state it leaves can differ from the Python law's at the raise; at most 64 names.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from robot_msgs.control.joint_command import (
    ALL_JOINTS,
    EffortStall,
    Elapsed,
    JointCommandSequence,
    Reached,
    Settled,
    Stall,
)
from robot_msgs.control.joint_command_controller import (
    Event,
    FollowRequest,
    JointCommandController,
    JointCommandResult,
    JointCommandTick,
    _ExternalFollow,
    _Follow,
    _JointView,
    _Run,
    default_follower,
    refuse_current,
)
from robot_msgs.control.primitives import (
    Above,
    Below,
    Command,
    Condition,
    Delay,
    Drift,
    FollowEnded,
    InCollision,
    Record,
    RelaySwitches,
    Ringing,
    TrackingError,
    TravelEnd,
    ZeroCrossing,
)
from robot_msgs.control.servo_command import ServoCommand
from robot_msgs.std import Header

CHECKOUT = Path(__file__).resolve().parents[3]
CPP_DIR = CHECKOUT / "cpp"
HEADER = CPP_DIR / "include" / "robot_msgs" / "joint_command_controller.hpp"
SHIM = CPP_DIR / "jcc_capi.cpp"
ABI_VERSION = 1
MAX_NAMES = 64
# WHY these flags: -ffp-contract=off keeps a * b + c from fusing (Python rounds each operation); no -ffast-math keeps
# IEEE semantics (a NaN measurement stays NaN, comparisons with NaN stay false).
COMPILE_FLAGS = ("-std=c++17", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-fno-fast-math")

_MODE = {"limp": 0, "stop": 1, "brake": 2, "hold": 3, "velocity": 5, "effort": 6, "effort_ramp": 7, "excite": 8,
         "relay": 9, "heat": 10, "follow": 11, "position": 12, "move_by": 13, "define": 14}
_DRIVE_TEXT = {0: "limp", 1: "stop", 2: "brake", 3: "hold", 4: "ramp", 5: "velocity", 6: "effort", 7: "effort_ramp",
               8: "excite", 9: "relay", 10: "heat", 11: "follow"}
_SERVO = ("position", "stop", "brake")
_STATUS = ("running", "done", "aborted", "preempted", "stopped", "faulted", "rejected")
_CHANNEL = ("position", "velocity", "effort", "temperature", "voltage")
_CHANNEL_CODE = {name: k for k, name in enumerate(_CHANNEL)}
_PRED = {Elapsed: 0, Reached: 1, Settled: 2, Stall: 3, EffortStall: 4, InCollision: 5, TravelEnd: 6, FollowEnded: 7,
         Drift: 8, Ringing: 9, TrackingError: 10, Above: 11, Below: 12, RelaySwitches: 13}
_KIND_RUN, _KIND_SENT, _KIND_HELD, _KIND_LATCHED, _KIND_SLACK = 1, 2, 3, 4, 5
_WHY_GOAL, _WHY_FAULT = 0, 1
(_OP_CREATE, _OP_ADVANCE, _OP_WIRE, _OP_ENDED, _OP_REMAINING, _OP_POINT, _OP_EXCITE, _OP_CONTACT, _OP_REDUCE,
 _OP_FLUSH) = range(1, 11)
_FAILED = -999
_EFFECTS_CAPACITY = 4096
_EXPERIMENT_STRIDE = 1 << 16


# ── the C structs ──────────────────────────────────────────────────────────────────────────────────────────────────


class _JC(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("mode", "joint", "ref", "pad")] + [
        (n, ctypes.c_double) for n in ("position", "distance", "speed", "max_effort", "feedforward", "velocity",
                                       "stiffness", "damping", "rate", "limit", "amplitude", "level_low",
                                       "level_high", "hysteresis", "d_axis_current")]


class _Pred(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("kind", "joint", "slot", "measure", "has_effort", "channel", "n",
                                              "jfirst", "jcount", "wfirst", "wcount", "pad")] + [
        (n, ctypes.c_double) for n in ("a", "b", "c", "d")]


class _Rec(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("joint", "channel", "ref", "pad")]


class _Step(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("kind", "first", "count", "ffirst", "fcount", "mode_any",
                                              "has_timeout", "reduce_kind", "rfirst", "rcount", "sample", "gfirst",
                                              "gcount", "reduce_joint", "pad0", "pad1")] + [("seconds", ctypes.c_double)]


class _Group(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("first", "count", "external", "pad")]


_EFFECT_DTYPE = np.dtype([("kind", "<i4"), ("slot", "<i4"), ("joint", "<i4"), ("a", "<i4"), ("b", "<i4"),
                          ("c", "<i4"), ("d", "<i4"), ("pad", "<i4"), ("mask", "<i8"), ("x", "<f8"), ("y", "<f8"),
                          ("z", "<f8")])

_M = MAX_NAMES
_TICK_OUT_FIELDS = [
    *[(n, ctypes.c_double * _M) for n in ("position", "velocity", "feedforward", "max_effort", "stiffness", "damping",
                                          "heat")],
    ("servo_mode", ctypes.c_int32 * _M), ("pre_mode", ctypes.c_int32 * _M), ("clearing", ctypes.c_int32 * _M),
    ("explicit_gains", ctypes.c_int32), ("any_heat", ctypes.c_int32), ("n_defines", ctypes.c_int32),
    ("define_name", ctypes.c_int32 * _M), ("define_value", ctypes.c_double * _M),
    *[(n, ctypes.c_int32 * _M) for n in ("writer_kind", "writer_run", "has_drive", "drive_mode", "drive_frozen",
                                         "drive_follow", "drive_ref", "latched_mode")],
    *[(n, ctypes.c_double * _M) for n in ("drive_setpoint", "drive_target", "drive_speed", "drive_velocity",
                                          "drive_effort")],
    ("run_id", ctypes.c_int64 * _M),
    ("n_follows", ctypes.c_int32), ("follow_run", ctypes.c_int32 * _M), ("follow_ref", ctypes.c_int32 * _M),
    ("n_running", ctypes.c_int32), ("running_slot", ctypes.c_int32 * 64), ("running_pc", ctypes.c_int64 * 64),
]


class _TickOut(ctypes.Structure):
    _fields_ = _TICK_OUT_FIELDS


_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                             ctypes.c_double, ctypes.POINTER(ctypes.c_double))


# ── the library: built on first use ────────────────────────────────────────────────────────────────────────────────

_LIB: ctypes.CDLL | None = None
_LIB_ERROR = ""
_LIB_LOCK = threading.Lock()


def _cache_dir() -> Path:
    if os.environ.get("ROBOT_MSGS_CACHE"):
        return Path(os.environ["ROBOT_MSGS_CACHE"])
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "robot_msgs"


def _build() -> Path:
    override = os.environ.get("ROBOT_MSGS_JCC_LIB")
    if override:
        return Path(override)
    if not HEADER.exists() or not SHIM.exists():
        raise OSError(f"the C++ sources are not here ({CPP_DIR}): C++ runs from a source checkout of robot_msgs")
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        raise OSError("no C++ compiler (g++ or $CXX) on PATH")
    digest = hashlib.sha256()
    for part in (HEADER.read_bytes(), SHIM.read_bytes(), " ".join(COMPILE_FLAGS).encode(), compiler.encode()):
        digest.update(part)
    target = _cache_dir() / f"librobot_msgs_jcc-{digest.hexdigest()[:16]}.so"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        built = Path(scratch) / target.name
        done = subprocess.run([compiler, *COMPILE_FLAGS, f"-I{CPP_DIR / 'include'}", str(SHIM), "-o", str(built)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise OSError(f"the C++ JointCommandController did not build: {done.stderr.strip()[:2000]}")
        os.replace(built, target)  # WHY a rename: another process building the same hash never sees half a file
    return target


def _library() -> ctypes.CDLL:
    global _LIB, _LIB_ERROR
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if _LIB_ERROR:
            raise OSError(_LIB_ERROR)
        try:
            lib = ctypes.CDLL(str(_build()))
            if lib.rm_jcc_abi() != ABI_VERSION:
                raise OSError(f"the C++ library's ABI is {lib.rm_jcc_abi()}, this adapter speaks {ABI_VERSION}")
            sizes = (ctypes.c_int * 8)()
            lib.rm_jcc_sizes(sizes)
            want = (ctypes.sizeof(_JC), ctypes.sizeof(_Pred), ctypes.sizeof(_Rec), ctypes.sizeof(_Step),
                    ctypes.sizeof(_Group), _EFFECT_DTYPE.itemsize, ctypes.sizeof(_TickOut), MAX_NAMES)
            if tuple(sizes) != want:
                raise OSError(f"the C++ structs ({tuple(sizes)}) and this adapter's ({want}) differ")
            vp, i32, f64, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int64
            lib.rm_jcc_create.restype = vp
            lib.rm_jcc_create.argtypes = [i32, vp, vp, f64, vp, vp, i32, _CALLBACK, i32]
            lib.rm_jcc_destroy.argtypes = [vp]
            lib.rm_jcc_new_slot.argtypes = [vp]
            lib.rm_jcc_load.argtypes = [vp, i32, i64, vp, i32, vp, i32, vp, i32, vp, i32, vp, i32, vp, i32, i32, vp,
                                        i32, f64, i32]
            lib.rm_jcc_submit.argtypes = [vp, i32]
            lib.rm_jcc_stop.argtypes = [vp, vp]
            lib.rm_jcc_send.argtypes = [vp, i32, f64, f64, f64, f64, f64, f64, i32]
            lib.rm_jcc_running.argtypes = [vp]
            lib.rm_jcc_claimed.argtypes = [vp, i32]
            lib.rm_jcc_tick.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, vp, vp, vp, f64, i32, f64, vp]
            _LIB = lib
            return lib
        except OSError as error:
            _LIB_ERROR = str(error)
            raise


def cpp_available(joint_names: Any = (), *args: Any, **kwargs: Any) -> str:
    """"" when the C++ JointCommandController can run here, else one sentence saying why not."""
    try:
        if len(tuple(joint_names)) > MAX_NAMES:
            return f"the C++ law holds at most {MAX_NAMES} joints"
    except TypeError:
        pass
    try:
        _library()
    except OSError as error:
        return str(error)
    return ""


def _f(value: Any) -> float:
    return math.nan if value is None else float(value)


# ── one run's Python side: words and objects ───────────────────────────────────────────────────────────────────────


class _PyRun:
    """What the Python law's `_Run` keeps beside its numbers: events, records, touches, samples, hard stops, zeros,
    its reason. `_Run`'s own `_reduce`, `_reduce_midpoint`, `_zero` and `result` run on it unchanged."""

    _reduce = _Run._reduce
    _reduce_midpoint = _Run._reduce_midpoint
    _zero = _Run._zero
    result = _Run.result

    def __init__(self, run_id: int, client: str, sequence: JointCommandSequence, program: tuple) -> None:
        self.id, self.client, self.goal, self.program = run_id, client, sequence, program
        self.status, self.reason = "running", ""
        self.events: list[Event] = []
        self.records: dict[str, list] = {}
        self.touches: dict[tuple[str, str], list[float]] = {}
        self.samples: dict[tuple[str, str], list[tuple[float, float]]] = {}
        self.hardstops: dict = {}
        self.zeros: dict = {}
        self.recs: list[tuple[str, str]] = []
        self.groups: dict[tuple[int, int], tuple] = {}
        self.experiments: list = []
        self.follow_refs: list[int] = []
        self.defined: float | None = None

    def abort(self, reason: str) -> None:  # the reductions' abort (the law's status is "running" there)
        if self.status == "running":
            self.status, self.reason = "aborted", reason

    def _define(self, joint: str, value: float, measured: Any, defines: Any, cap: float = math.nan) -> None:
        self.defined = value  # the law does the define itself

    def step_name(self, pc: int) -> str:
        program = self.program
        primitive = program[pc] if pc < len(program) else (program[-1] if program else None)
        return getattr(primitive, "name", "")

    def pending_text(self, pc: int) -> tuple[str, ...]:
        current = self.program[pc] if pc < len(self.program) else None
        if isinstance(current, Condition):
            return tuple(f"goal {self.id}: {type(p).__name__}" for p in current.until)
        if isinstance(current, Delay):
            return (f"goal {self.id}: Delay {current.seconds:g} s",)
        return ()


# ── the controller ─────────────────────────────────────────────────────────────────────────────────────────────────


class JointCommandControllerCpp(JointCommandController):
    """The JointCommandController, its tick-path state in C++; see the module docstring."""

    def __init__(self, joint_names, *, slack=None, detector=None, follower=default_follower, fault_policy=None) -> None:
        kwargs: dict[str, Any] = {"slack": slack, "detector": detector, "follower": follower,
                                  "fault_policy": fault_policy}
        # WHY the reference's own __init__: the same validation and refusals, word for word
        JointCommandController.__init__(self, joint_names, **kwargs)
        n = len(self.joint_names)
        if n > MAX_NAMES:
            raise ValueError(f"JointCommandControllerCpp holds at most {MAX_NAMES} joints, got {n}")
        lib = _library()
        self._lib = lib
        self._names: list[str] = list(self.joint_names)
        self._name_id: dict[str, int] = {name: k for k, name in enumerate(self._names)}
        self._effects = np.zeros(_EFFECTS_CAPACITY, dtype=_EFFECT_DTYPE)
        self._n_effects = np.zeros(1, dtype=np.int64)
        slack_codes = np.array([_MODE[self._slack[j]] for j in self.joint_names] or [0], dtype=np.int32)
        policy = self._fault_policy
        on_abort = np.array([{"hold": 1, "brake": 2}.get(policy.on_abort.get(j), 0) for j in self.joint_names] or [0],
                            dtype=np.int32)
        self._callback = _CALLBACK(self._answer)  # WHY kept: the law calls it for as long as it lives
        self._handle = lib.rm_jcc_create(
            n, slack_codes.ctypes.data, on_abort.ctypes.data, _f(policy.max_speed), self._effects.ctypes.data,
            self._n_effects.ctypes.data, _EFFECTS_CAPACITY, self._callback, 1 if detector is not None else 0)
        self._keep = (slack_codes, on_abort)
        self._runs: dict[int, _PyRun] = {}
        self._follows: dict[int, Any] = {}
        self._next_ref = 0
        self._why: dict[str, str] = {}
        self._end_reason = ""
        self._error: BaseException | None = None
        self._out = _TickOut()
        self._out_address = ctypes.addressof(self._out)
        # numpy views on the law's output block: one copy per array per tick, no per-element Python floats
        self._wire_views = {name: np.ctypeslib.as_array(getattr(self._out, name))[: len(self.joint_names)]
                            for name in ("position", "velocity", "feedforward", "max_effort", "stiffness", "damping",
                                         "heat")}
        self._state: Any = None
        self._view: Any = None
        self._contacts: Any = None
        self._board: dict = {}
        self._state_names: tuple | None = None
        self._state_of_name = np.full(MAX_NAMES, -1, dtype=np.int32)
        self._name_of_state = np.zeros(0, dtype=np.int32)
        self._board_codes = np.zeros(MAX_NAMES, dtype=np.int32)
        self._index: dict[str, int] = {}

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.rm_jcc_destroy(handle)
            self._handle = None

    # ── the five calls ─────────────────────────────────────────────────────────────────────────────────────────────

    @property
    def status(self):
        if self._lib.rm_jcc_running(self._handle):
            return "executing"
        if self._last_goal is None:
            return "idle"
        last = self._results.get(self._last_goal)
        if last is None:
            return "executing"
        return {"done": "done", "aborted": "fault", "faulted": "fault"}.get(last.status, "idle")

    def submit(self, sequence: JointCommandSequence, *, client: str = "") -> int:
        run_id = self._next_id
        self._next_id += 1
        self._last_goal = run_id
        try:
            if not isinstance(sequence, JointCommandSequence):
                raise TypeError(f"submit takes a JointCommandSequence, got {type(sequence).__name__}")
            joints = self._claims(sequence)
            unknown = sorted(set(joints) - set(self.joint_names))
            if unknown:
                raise ValueError(f"unknown joints {unknown}")
            refuse_current(sequence)
        except (ValueError, TypeError) as error:
            self._results[run_id] = JointCommandResult("rejected", str(error))
            return run_id
        program = sequence.primitives
        run = _PyRun(run_id, client, sequence, program)
        slot = self._lib.rm_jcc_new_slot(self._handle)
        self._drain()
        self._runs[slot] = run
        rows = self._compile(run, program, slot)
        self._load(slot, run, rows, joints, sequence)
        self._end_reason = f"preempted by goal {run_id} from {client}"
        self._lib.rm_jcc_submit(self._handle, slot)
        self._drain()
        return run_id

    def stop(self, *, client: str = "", joints: tuple[str, ...] | None = None) -> None:
        named = tuple(self.joint_names if joints is None else joints)
        mask = np.zeros(MAX_NAMES, dtype=np.uint8)
        for joint in named:
            k = self._name_id.get(joint) if isinstance(joint, str) else None
            if k is not None and k < len(self.joint_names):
                mask[k] = 1
        if any(self._lib.rm_jcc_claimed(self._handle, k) for k in np.flatnonzero(mask).tolist()):
            self._end_reason = f"stop from {client} on {', '.join(named)}"
        self._lib.rm_jcc_stop(self._handle, mask.ctypes.data)
        self._drain()
        for joint in named:
            if joint in self._writer:
                self._why[joint] = f"stop from {client}"

    def send(self, command: ServoCommand, *, client: str = "") -> bool:
        if command.d_axis_current is not None and np.isfinite(command.d_axis_current).any():
            return False
        names = tuple(command.name)
        n = len(self.joint_names)
        for joint in names:
            k = self._name_id.get(joint)
            if (k is not None and k < n and self._lib.rm_jcc_claimed(self._handle, k)) or joint not in self._writer:
                return False

        def value(values: Any, i: int, default: float) -> float:
            return default if values is None else float(values[i])

        for i, joint in enumerate(names):
            self._lib.rm_jcc_send(
                self._handle, self._name_id[joint], float(command.position[i]), value(command.velocity, i, math.nan),
                value(command.feedforward_effort, i, math.nan), value(command.max_effort, i, math.nan),
                value(command.stiffness, i, math.nan), value(command.damping, i, math.nan),
                _SERVO.index(command.mode_of(joint)))
            self._why[joint] = client
        self._drain()
        return True

    def result(self, goal_id: int) -> JointCommandResult | None:
        return self._results.get(goal_id)

    def tick(self, state: Any, dt: float, *, board_mode=None) -> JointCommandTick:
        board_mode = board_mode or {}
        self._time += dt
        self._ticks += 1
        names = state.name
        position = np.ascontiguousarray(state.position, dtype=np.float64)
        if names != self._state_names or len(self._names) != self._names_seen:
            self._map_state(names)
        if len(position) != len(names):
            dict(zip(state.name, (float(v) for v in state.position), strict=True))  # raises the Python law's error
        velocity = state.velocity
        if velocity is not None:
            velocity = np.ascontiguousarray(velocity, dtype=np.float64)
            if len(velocity) != len(names):
                dict(zip(state.name, (float(v) for v in state.velocity), strict=True))
        effort = _array(state.effort)
        temperature = _array(getattr(state, "temperature", None))
        voltage = _array(getattr(state, "voltage", None))
        codes = getattr(state, "fault", None)
        codes = None if codes is None else np.ascontiguousarray(codes, dtype=np.int64)
        board = self._board_codes
        board[:] = 0
        if board_mode:
            for k, joint in enumerate(self.joint_names):
                mode = board_mode.get(joint)
                if mode is not None:
                    board[k] = 1 if mode == "timeout" else 2 if mode == "fault" else 3
        stamp = getattr(state.header, "stamp", 0.0)
        self._state, self._view, self._contacts, self._board = state, None, None, board_mode
        out = self._out
        code = self._lib.rm_jcc_tick(
            self._handle, len(names), position.ctypes.data, None if velocity is None else velocity.ctypes.data,
            None if effort is None else effort.ctypes.data, None if temperature is None else temperature.ctypes.data,
            None if voltage is None else voltage.ctypes.data, None if codes is None else codes.ctypes.data,
            self._state_of_name.ctypes.data, self._name_of_state.ctypes.data, board.ctypes.data,
            math.nan if stamp is None else float(stamp), len(self._names), dt, self._out_address)
        self._drain()
        if code == -1:
            self._state = None
            raise ValueError("JointCommandController needs measured velocities")
        if code == -2:
            error, self._error = self._error, None
            self._state = None
            raise error
        n = len(self.joint_names)
        nan = math.nan
        views = self._wire_views
        stiffness = views['stiffness'].copy()
        damping = views['damping'].copy()
        modes = tuple(_SERVO[m] for m in out.servo_mode[:n])
        header = getattr(state, "header", None) or Header()
        command = ServoCommand(
            name=self.joint_names,
            position=views['position'].copy(),
            velocity=views['velocity'].copy(),
            feedforward_effort=views['feedforward'].copy(),
            stiffness=stiffness if out.explicit_gains else None,
            damping=damping if out.explicit_gains else None,
            max_effort=views['max_effort'].copy(),
            d_axis_current=views['heat'].copy() if out.any_heat else None,
            state_stamp=header.stamp,
            mode=modes,
            header=Header(stamp=header.stamp, frame_id=header.frame_id),
        )
        self._last_command = command
        names_by_id = self._names
        defines = {names_by_id[out.define_name[k]]: out.define_value[k] for k in range(out.n_defines)}
        log = self._log(out, board_mode)
        follows = self._lent(out)
        live = {request.id for request in follows}
        for request_id in [r for r in self._reports if r not in live]:
            del self._reports[request_id]
        self._state = self._view = self._contacts = None
        del nan
        return JointCommandTick(command=command, defines=defines, log=log, follows=follows)

    # ── submit: the sequence as rows of numbers ────────────────────────────────────────────────────────────────────

    def _id(self, name: str) -> int:
        k = self._name_id.get(name)
        if k is None:
            if len(self._names) >= MAX_NAMES:
                raise ValueError(f"JointCommandControllerCpp reads at most {MAX_NAMES} names")
            k = self._name_id[name] = len(self._names)
            self._names.append(name)
        return k

    def _compile(self, run: _PyRun, program: tuple, run_slot: int) -> tuple:
        steps, jcs, preds, recs, groups, pool = [], [], [], [], [], []
        slots = [0]

        def slot() -> int:
            slots[0] += 1
            return slots[0] - 1

        def rec(record: Record) -> _Rec:
            run.recs.append((record.joint, record.tag))
            return _Rec(self._id(record.joint), _CHANNEL_CODE[record.channel], len(run.recs) - 1, 0)

        def pred(p: Any) -> _Pred:
            row = _Pred(kind=_PRED[type(p)], joint=-1, slot=slot())
            multi = getattr(p, "joints", None) if isinstance(p, (Reached, Settled, TrackingError)) else None
            if multi is not None:
                row.jfirst, row.jcount = len(pool), len(multi)
                own: dict[str, int] = {}
                for joint in multi:
                    if joint not in own:
                        own[joint] = slot()
                    pool.extend((self._id(joint), own[joint]))
            elif hasattr(p, "joint"):
                row.joint = self._id(p.joint)
            watched = p.watched()
            row.wfirst, row.wcount = len(pool), len(watched)
            pool.extend(self._id(j) for j in watched)
            if isinstance(p, Elapsed):
                row.a = p.duration
            elif isinstance(p, Reached):
                row.a, row.b, row.c = p.tolerance, p.speed, p.dwell
            elif isinstance(p, Settled):
                row.b, row.c, row.measure = p.speed, p.dwell, 1 if p.measure == "position" else 0
            elif isinstance(p, Stall):
                row.a, row.b, row.c = p.lead, p.speed, p.dwell
            elif isinstance(p, EffortStall):
                row.a, row.b, row.c = p.effort, p.speed, p.dwell
            elif isinstance(p, InCollision):
                row.has_effort = p.effort is not None
                row.a = _f(p.effort)
            elif isinstance(p, FollowEnded):
                row.a = p.tolerance
            elif isinstance(p, Drift):
                row.a = p.max
            elif isinstance(p, Ringing):
                row.a, row.n, row.c = p.amplitude, p.cycles, p.window
            elif isinstance(p, TrackingError):
                row.a, row.c = p.max, p.dwell
            elif isinstance(p, (Above, Below)):
                row.channel, row.a = _CHANNEL_CODE[p.channel], p.limit
            elif isinstance(p, RelaySwitches):
                row.n = p.n
            return row

        for pc, primitive in enumerate(program):
            step = _Step(sample=-1, reduce_joint=-1)
            if isinstance(primitive, Command):
                step.kind, step.first = 0, len(jcs)
                if isinstance(primitive.reduce, ZeroCrossing):
                    step.reduce_kind, step.reduce_joint = 2, self._id(primitive.reduce.joint)
                elif primitive.reduce is not None:
                    step.reduce_kind, step.reduce_joint = 1, self._id(primitive.reduce.joint)
                follows: dict[tuple, list] = {}
                for command in primitive.commands:
                    if command.mode == "follow":
                        follows.setdefault((id(command.trajectory), command.via), []).append(command)
                        continue
                    if command.mode not in _MODE:
                        raise ValueError(f"JointCommandController: no JointCommand mode {command.mode!r}")
                    ref = run_slot * _EXPERIMENT_STRIDE + len(run.experiments)
                    run.experiments.append(command)
                    excitation = command.excitation
                    levels = command.levels or (math.nan, math.nan)
                    jcs.append(_JC(
                        mode=_MODE[command.mode], joint=-1 if command.joint == ALL_JOINTS else self._id(command.joint),
                        ref=ref, position=_f(command.position), distance=_f(command.distance), speed=_f(command.speed),
                        max_effort=_f(command.max_effort), feedforward=float(command.feedforward_effort),
                        velocity=_f(command.velocity), stiffness=_f(command.stiffness), damping=_f(command.damping),
                        rate=_f(command.rate), limit=_f(command.limit),
                        amplitude=math.nan if excitation is None else float(excitation.amplitude),
                        level_low=float(levels[0]), level_high=float(levels[1]), hysteresis=_f(command.hysteresis),
                        d_axis_current=_f(command.d_axis_current)))
                step.count = len(jcs) - step.first
                step.gfirst = len(groups)
                for g, ((_, via), group) in enumerate(follows.items()):
                    joints = tuple(c.joint for c in group)
                    caps = {c.max_effort for c in group}
                    cap = caps.pop() if len(caps) == 1 else None
                    run.groups[(pc, g)] = (group[0].trajectory, joints, cap, via)
                    groups.append(_Group(len(pool), len(joints), via is not None, 0))
                    pool.extend(self._id(j) for j in joints)
                step.gcount = len(groups) - step.gfirst
            elif isinstance(primitive, Delay):
                step.kind, step.seconds = 1, primitive.seconds
            elif isinstance(primitive, Condition):
                step.kind = 2
                until = [pred(p) for p in primitive.until]
                fails = [pred(f.predicate) for f in primitive.fail]
                step.first, step.count = len(preds), len(until)
                preds.extend(until)
                step.ffirst, step.fcount = len(preds), len(fails)
                preds.extend(fails)
                step.mode_any = primitive.mode == "any"
                step.has_timeout = primitive.timeout is not None
                step.seconds = 0.0 if primitive.timeout is None else primitive.timeout
                records = primitive.record
                if isinstance(records, Record):
                    records = (records,)
                step.rfirst = len(recs)
                recs.extend(rec(r) for r in records or ())
                step.rcount = len(recs) - step.rfirst
                if primitive.sample is not None:
                    recs.append(rec(primitive.sample))
                    step.sample = len(recs) - 1
            else:
                raise TypeError(f"JointCommandController: {type(primitive).__name__} is not a primitive")
            steps.append(step)
        return steps, jcs, preds, recs, groups, pool, slots[0]

    def _load(self, slot: int, run: _PyRun, rows: tuple, joints: tuple, sequence: JointCommandSequence) -> None:
        steps, jcs, preds, recs, groups, pool, nslots = rows

        def array(kind, items):
            return (kind * max(1, len(items)))(*items)

        joint_ids = (ctypes.c_int32 * max(1, len(joints)))(*(self._name_id[j] for j in joints))
        pool_array = (ctypes.c_int32 * max(1, len(pool)))(*pool)
        self._lib.rm_jcc_load(
            self._handle, slot, run.id, array(_Step, steps), len(steps), array(_JC, jcs), len(jcs),
            array(_Pred, preds), len(preds), array(_Rec, recs), len(recs), array(_Group, groups), len(groups),
            pool_array, len(pool), nslots, joint_ids, len(joints), _f(sequence.max_speed),
            1 if sequence.guard_policy == "abort" else 0)

    # ── the law's questions ────────────────────────────────────────────────────────────────────────────────────────

    def _joint_view(self) -> Any:
        if self._view is None:
            detector = self._detector
            contacts = self._contact_function() if detector is not None else None
            self._view = _JointView(self._state, self._index, contacts)
        return self._view

    def _contact_function(self):
        if self._contacts is None:
            detector, state, command, time = self._detector, self._state, self._last_command, self._time

            @functools.cache
            def contacts():
                return detector.contact(state, command, time)

            self._contacts = contacts
        return self._contacts

    def _answer(self, op: int, a: int, b: int, c: int, x: float, out: Any) -> int:
        try:
            if op == _OP_ADVANCE:
                follow = self._follows[a]
                follow.advance(self._joint_view(), x)
                return 1 if getattr(follow, "external", False) and follow.status == "aborted" else 0
            if op == _OP_WIRE:
                values = self._follows[a].wire(self._names[c])
                for k in range(6):
                    out[k] = values[k]
                return 0
            if op == _OP_ENDED:
                follow = self._follows[a]
                if b == 1:
                    return 1 if getattr(follow, "external", False) else 0
                return 1 if follow.ended else 0
            if op == _OP_REMAINING:
                follow = self._follows[a]
                out[0] = (math.nan if follow.cap is None else follow.cap) if b == 1 else follow.remaining_s
                return 0
            if op == _OP_POINT:
                follow, joint = self._follows[a], self._names[b]
                if c == 1:
                    if joint in follow.column:
                        out[0] = follow.last[joint]
                        return 1
                    return 0
                if isinstance(follow, _ExternalFollow):
                    tape = follow.trajectory
                    sample_at = getattr(tape, "joint_state_at", None) or tape.command_at
                    point = sample_at(tape.start_time + follow.clock_s, extrapolate="clamp")
                else:
                    point = follow.command
                out[0] = float(point.position[point.name.index(joint)])
                return 0
            if op == _OP_EXCITE:
                out[0] = self._experiment_of(a).excitation.effort_at(x)
                return 0
            if op == _OP_CONTACT:
                return 1 if bool(self._contact_function()().get(self._names[a], False)) else 0
            if op == _OP_CREATE:
                return self._create_follow(a, b, c)
            if op == _OP_REDUCE:
                self._drain()
                return self._reduce(a, b, x, out)
            if op == _OP_FLUSH:
                self._drain()
                return 0
        except BaseException as error:  # noqa: BLE001  WHY: re-raised by tick once the law has unwound
            self._error = error
            return _FAILED
        return 0

    def _experiment_of(self, ref: int):
        slot, index = divmod(ref, _EXPERIMENT_STRIDE)
        return self._runs[slot].experiments[index]

    def _create_follow(self, slot: int, pc: int, g: int) -> int:
        run = self._runs[slot]
        trajectory, joints, cap, via = run.groups[(pc, g)]
        if via is None:
            follow = _Follow(trajectory, joints, cap, self._follower)
        else:
            follow = _ExternalFollow(self._new_follow_id(), run.id, trajectory, joints, cap, via, self._reports)
        follow.advance(self._joint_view(), 0.0)
        ref = self._next_ref
        self._next_ref += 1
        self._follows[ref] = follow
        run.follow_refs.append(ref)
        return ref

    def _reduce(self, slot: int, pc: int, measured_value: float, out: Any) -> int:
        run = self._runs[slot]
        command = run.program[pc]
        reduce = command.reduce
        measured = {reduce.joint: measured_value}
        run.defined, run.status = None, "running"
        if isinstance(reduce, ZeroCrossing):
            run._zero(reduce, measured, {})
        else:
            run._reduce(command, measured, {})
        if run.status != "running":
            return 1
        if run.defined is not None:
            out[0] = run.defined
            return 2
        return 0

    # ── mirror the law's effects ───────────────────────────────────────────────────────────────────────────────────

    def _drain(self) -> None:
        count = int(self._n_effects[0])
        if not count:
            return
        rows = self._effects[:count].tolist()
        self._n_effects[0] = 0
        names = self._names
        for kind, slot, joint, a, b, c, d, _, mask, x, y, z in rows:
            run = self._runs.get(slot)
            if kind == 1:  # follow aborted
                follow = self._follows[a]
                reason = f"follow via {follow.request.via} aborted: {follow.message or 'no reason given'}"
                run.events.append(Event(x, "follow", None, reason))
                if b:
                    run.reason = reason
            elif kind == 2:
                run.events.append(Event(x, "condition", None, f"{run.program[a].name}: done"))
            elif kind == 3:
                fail = run.program[a].fail[b]
                if isinstance(fail.predicate, TrackingError):
                    joints = [j for k, j in enumerate(fail.predicate.joints) if mask >> k & 1]
                    run.reason = f"{fail.reason} ({', '.join(joints)})"
                else:
                    run.reason = fail.reason
            elif kind == 4:
                primitive = run.program[a]
                if b:
                    run.reason = (
                        f"timeout: step {primitive.name!r} was not done within {x:.2f} s "
                        f"(waiting on {', '.join(type(p).__name__ for p in primitive.until)})"
                    )
                run.events.append(Event(y, "timeout", None, primitive.name))
            elif kind == 5:
                name = names[joint]
                message = f"{name} was driven faster than {x:g} rad/s ({y:+.2f}, its drive pushing that way)"
                if a:
                    run.reason = f"guard: {message}"
                    run.events.append(Event(z, "guard", name, message))
                else:
                    run.events.append(Event(z, "guard", name, message + "; continuing"))
            elif kind == 6:
                run.reason = f"finished all {a} primitives"
            elif kind == 7:
                run.events.append(Event(x, "relay", names[joint], f"switch {a}"))
            elif kind == 8:
                record_joint, tag = run.recs[a]
                run.records.setdefault(tag, []).append((x, record_joint, _CHANNEL[b], y))
            elif kind == 9:
                record_joint, tag = run.recs[a]
                run.touches.setdefault((record_joint, tag), []).append(x)
            elif kind == 10:
                record_joint, tag = run.recs[a]
                run.samples.setdefault((record_joint, tag), []).append((x, y))
            elif kind == 11:
                name = names[joint]
                prefix = f"touch:{name}:"
                for key, values in run.touches.items():
                    recorded_joint, tag = key
                    if recorded_joint == name and tag.startswith(prefix):
                        run.touches[key] = [position + x for position in values]
            elif kind == 12:
                status = _STATUS[a]
                if b == 1:
                    name = names[joint]
                    reason = f"{name} board fault (mode {self._board.get(name)!r}, fault code {c})"
                elif b == 2:
                    reason = self._end_reason
                else:
                    reason = run.reason
                self._results[run.id] = run.result(status, reason)
            elif kind == 13:
                name = names[joint]
                if d == _WHY_FAULT:
                    self._why[name] = f"{name} board fault (mode {self._board.get(name)!r}, fault code {c})"
                else:
                    self._why[name] = f"goal {b} {_STATUS[c]}"
            elif kind == 14:
                gone = self._runs.pop(slot, None)
                if gone is not None:
                    for ref in gone.follow_refs:
                        self._follows.pop(ref, None)

    # ── what the tick hands back besides the command ───────────────────────────────────────────────────────────────

    def _map_state(self, names: tuple) -> None:
        self._state_names = names
        self._names_seen = len(self._names)
        self._index = {name: i for i, name in enumerate(names)}
        self._state_of_name[:] = -1
        for k, name in enumerate(self._names):
            self._state_of_name[k] = self._index.get(name, -1)
        self._name_of_state = np.array([self._name_id.get(name, -1) for name in names] or [0], dtype=np.int32)

    _names_seen = 0

    def _log(self, out: _TickOut, board_mode) -> dict:
        n = len(self.joint_names)
        intents: dict[str, str] = {}
        kinds, has_drive = out.writer_kind, out.has_drive
        for j in range(n):
            joint = self.joint_names[j]
            kind = kinds[j]
            if kind == _KIND_RUN:
                run = self._runs[out.writer_run[j]]
                if not has_drive[j]:
                    text = f"goal {run.id}: not commanded yet (limp)"
                else:
                    text = f"goal {run.id}: {self._drive_text(out, j, run)}"
            elif kind == _KIND_SENT:
                text = f"send from {self._why.get(joint, '')}"
            elif kind == _KIND_HELD:
                text = f"hold ({self._why.get(joint, '')})"
            elif kind == _KIND_LATCHED:
                text = f"{_DRIVE_TEXT[out.latched_mode[j]]} ({self._why.get(joint, '')})"
            elif kind == _KIND_SLACK:
                mode = "stop" if board_mode.get(joint) == "fault" else _DRIVE_TEXT[out.latched_mode[j]]
                text = f"{mode} ({self._why.get(joint, '')})"
            else:
                text = "limp (no writer)"
            if out.clearing[j] and out.pre_mode[j] != 1:
                text += "; stop to clear the watchdog latch"
            intents[joint] = text
        running = [(self._runs[out.running_slot[k]], out.running_pc[k]) for k in range(out.n_running)]
        last = running[-1] if running else None
        return {
            "goal": None if last is None else last[0].id,
            "step": None if last is None else last[0].step_name(last[1]),
            "goals": {run.id: run.step_name(pc) for run, pc in running},
            "status": self.status,
            "intent": intents,
            "pending": tuple(text for run, pc in running for text in run.pending_text(pc)),
        }

    def _drive_text(self, out: _TickOut, j: int, run: _PyRun) -> str:
        mode = out.drive_mode[j]
        if mode == 4:
            return (f"ramp to {out.drive_target[j]:+.4f} at {out.drive_speed[j]:g} rad/s "
                    f"(setpoint {out.drive_setpoint[j]:+.4f})")
        if mode == 3:
            return f"hold {out.drive_setpoint[j]:+.4f}"
        if mode == 5:
            return f"velocity {out.drive_velocity[j]:+.3f} rad/s" + (" (done: holding)" if out.drive_frozen[j] else "")
        if mode in (6, 7, 8, 9):
            return f"{_DRIVE_TEXT[mode]} {out.drive_effort[j]:+.3f} N·m"
        if mode == 10:
            return f"heat {self._experiment_of(out.drive_ref[j]).d_axis_current:g} A (d-axis)"
        if mode == 11:
            return self._follows[out.drive_follow[j]].text()
        return _DRIVE_TEXT[mode]

    def _lent(self, out: _TickOut) -> tuple[FollowRequest, ...]:
        requests = []
        for k in range(out.n_follows):
            slot = out.follow_run[k]
            request = self._follows[out.follow_ref[k]].request
            joints = tuple(
                j for j in request.joints
                if j in self._name_id and self._name_id[j] < len(self.joint_names)
                and out.writer_kind[self._name_id[j]] == _KIND_RUN and out.writer_run[self._name_id[j]] == slot
            )
            if joints != request.joints:
                request = FollowRequest(request.id, request.goal, request.via, request.trajectory.select(joints),
                                        joints, request.max_effort)
            requests.append(request)
        return tuple(requests)


def _array(values: Any) -> np.ndarray | None:
    return None if values is None else np.ascontiguousarray(values, dtype=np.float64)


__all__ = ["JointCommandControllerCpp", "cpp_available"]
