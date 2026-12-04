"""Lockstep: the Python JointCommandController and its C++ twin JointCommandControllerCpp driven by the same calls,
compared bit for bit after every call (not a test module; tests/test_cpp_parity_jcc.py and jcc_lockstep_plugin.py use it).

`Lockstep(...)` takes the JointCommandController's arguments, builds both sides, forwards each public call to both and
returns the Python side's answer, after checking: the same return value (or the same exception type and text), the
same `status`, and the same `result(goal)` for every goal submitted so far. Floats compare by their bits (NaN included),
numpy arrays by dtype, shape and bytes, mappings in their order, dataclasses field by field.

WHY a subclass of JointCommandController: robot_msgs' ControllerManager tells a JCC apart with isinstance (it hands it the
ServoState and routes its follows), so the lockstep must be one to stand where the reference stands.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from collections.abc import Mapping

import numpy as np

from robot_msgs.control.joint_command_controller import JointCommandController
from robot_msgs.control.joint_command_controller_cpp import JointCommandControllerCpp

COUNTS = {"calls": 0, "ticks": 0, "controllers": 0}


class Mismatch(AssertionError):
    pass


def _bits(x: float) -> bytes:
    return struct.pack("<d", x)


def same(a, b, path: str = "") -> None:
    """Raise Mismatch naming the first place `a` and `b` differ (bit for bit)."""
    if type(a) is not type(b):
        raise Mismatch(f"{path}: type {type(a).__name__} != {type(b).__name__} ({a!r} vs {b!r})")
    if isinstance(a, float):
        if _bits(a) != _bits(b):
            raise Mismatch(f"{path}: {a!r} != {b!r}")
        return
    if isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise Mismatch(f"{path}: array {a!r} != {b!r}")
        return
    if isinstance(a, np.generic):
        if a.tobytes() != b.tobytes():
            raise Mismatch(f"{path}: {a!r} != {b!r}")
        return
    if a is None or isinstance(a, (bool, int, str, bytes)):
        if a != b:
            raise Mismatch(f"{path}: {a!r} != {b!r}")
        return
    if isinstance(a, Mapping):
        if list(a.keys()) != list(b.keys()):
            raise Mismatch(f"{path}: keys {list(a.keys())} != {list(b.keys())}")
        for key in a:
            same(a[key], b[key], f"{path}[{key!r}]")
        return
    if isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise Mismatch(f"{path}: length {len(a)} != {len(b)} ({a!r} vs {b!r})")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
        return
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):
            same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
        return
    if a is b:
        return
    try:
        equal = a == b
    except Exception:  # noqa: BLE001
        equal = False
    if not (equal is True or getattr(equal, "all", lambda: False)()):
        raise Mismatch(f"{path}: {a!r} != {b!r}")


def _call(fn, *args, **kwargs):
    try:
        return ("ok", fn(*args, **kwargs))
    except Exception as error:  # noqa: BLE001
        return ("raised", error)


class Lockstep(JointCommandController):
    """See the module docstring."""

    def __init__(self, *args, **kwargs):  # noqa: D107  WHY no super().__init__: both sides are held, not inherited
        py = _call(JointCommandController, *args, **kwargs)
        cpp = _call(JointCommandControllerCpp, *args, **kwargs)
        self._check(py, cpp, "__init__", compare=False)
        object.__setattr__(self, "_lock_py", py[1])
        object.__setattr__(self, "_lock_cpp", cpp[1])
        object.__setattr__(self, "_lock_goals", [])
        COUNTS["controllers"] += 1

    def __getattr__(self, name):  # private reads go to the reference
        return getattr(object.__getattribute__(self, "_lock_py"), name)

    @staticmethod
    def _check(py, cpp, what, compare=True):
        if py[0] != cpp[0]:
            raise Mismatch(f"{what}: python {py[0]} {py[1]!r}, cpp {cpp[0]} {cpp[1]!r}")
        if py[0] == "raised":
            if type(py[1]) is not type(cpp[1]) or str(py[1]) != str(cpp[1]):
                raise Mismatch(f"{what}: python raised {py[1]!r}, cpp raised {cpp[1]!r}")
            raise py[1]
        if compare:
            same(py[1], cpp[1], what)

    def _both(self, what, name, *args, **kwargs):
        COUNTS["calls"] += 1
        py = _call(getattr(self._lock_py, name), *args, **kwargs)
        cpp = _call(getattr(self._lock_cpp, name), *args, **kwargs)
        try:
            self._check(py, cpp, what)
        finally:
            self._after(what)
        return py[1]

    def _after(self, what):
        same(self._lock_py.status, self._lock_cpp.status, f"{what} -> status")
        for goal in self._lock_goals:
            same(self._lock_py.result(goal), self._lock_cpp.result(goal), f"{what} -> result({goal})")

    @property
    def joint_names(self):
        return self._lock_py.joint_names

    @property
    def status(self):
        return self._lock_py.status

    def submit(self, sequence, *, client=""):
        goal = self._both("submit", "submit", sequence, client=client)
        self._lock_goals.append(goal)
        self._after("submit")
        return goal

    def stop(self, *, client="", joints=None):
        return self._both("stop", "stop", client=client, joints=joints)

    def send(self, command, *, client=""):
        return self._both("send", "send", command, client=client)

    def result(self, goal_id):
        return self._both("result", "result", goal_id)

    def follow_status(self, request_id, status, message=""):
        return self._both("follow_status", "follow_status", request_id, status, message)

    def tick(self, state, dt, *, board_mode=None):
        COUNTS["ticks"] += 1
        return self._both(f"tick {COUNTS['ticks']}", "tick", state, dt, board_mode=board_mode)


__all__ = ["COUNTS", "Lockstep", "Mismatch", "same", "math"]
