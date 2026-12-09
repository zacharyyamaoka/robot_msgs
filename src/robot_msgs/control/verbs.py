"""The hardware verbs (hwc/1, PEP 0003): the same small functions for a CLI, a script and an agent.

Each one acts only through the `HardwareInterface` (`hw.write` with a joint-named `ServoCommand`, `hw.configure`, or the
data-only `hw.rezero`) and returns what it did, so a verb works the same on every backend (kinematic, MuJoCo, remote, real).

    verbs.enable(hw)                          # hold where it is
    verbs.jog(hw, "can11_hinge", math.radians(2), speed=0.2)
    offsets = verbs.zero(hw, "can11_hinge")   # -> {joint: offset} for the calibration slot
    verbs.disable(hw)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from robot_msgs.control.servo_command import ServoCommand
from robot_msgs.control.servo_state import ServoState


def enable(hw: Any, joints: Iterable[str] | str | None = None) -> ServoCommand:
    """Hold `joints` (all when None) at their measured position: mode ``position``, zero velocity. Returns the command."""
    names = _names(hw, joints)
    state = hw.read()
    command = _command(names, _positions(state, names), np.zeros(len(names)), "position")
    hw.write(command)
    return command


def disable(hw: Any, joints: Iterable[str] | str | None = None) -> ServoCommand:
    """Mode ``stop`` (driver off; on moteus it also clears a fault) on `joints` (all when None). Returns the command."""
    return _mode(hw, joints, "stop")


def brake(hw: Any, joints: Iterable[str] | str | None = None) -> ServoCommand:
    """Mode ``brake`` (windings shorted: passive damping) on `joints` (all when None). Returns the command."""
    return _mode(hw, joints, "brake")


def zero(hw: Any, joint: str, at: float = 0.0) -> dict[str, float]:
    """Re-zero `joint` so its current reading becomes `at`; return ``{joint: new offset_rad}`` for the calibration slot.

    WHY data, not a board write: the zero is the table's ``joint = sign * servo + offset_rad`` (`JointTable.with_zero`), the
    same on every backend; writing a board's own zero register would make the table and the board disagree. Nothing is
    persisted: saving the returned offset is the caller's step (hwc/1's calibration/ slot is never read)."""
    state = hw.read()
    current = _positions(state, (joint,))[0]
    offset = float(hw.joints.joints[joint].offset_rad + (float(at) - current))
    hw.rezero({joint: offset})
    return {joint: offset}


def jog(hw: Any, joint: str, delta: float, *, speed: float) -> ServoState:
    """Move `joint` by `delta` (rad or m) along a linear ramp at `speed` (per s): one write + read per `hw.period_s`, then
    a hold at the target. Returns the last state read.

    WHY `speed` is required (Zach's no-artificial-guards rule): a default speed would be an agent-picked cap; the caller (a
    person on the CLI, a plan) names it, and a datasheet limit is checked where the datasheet is (robotparts), not here."""
    return _ramp(hw, {joint: _positions(hw.read(), (joint,))[0] + float(delta)}, speed)


def home(hw: Any, pose: Mapping[str, float] | None = None, *, speed: float,
         routine: Callable[[Any], Any] | None = None) -> Any:
    """Home: `routine(hw)` when given (a homing routine, e.g. sim2real's hard-stop finder), returned as is. Else ramp every
    joint in `pose` at `speed` to its target, `pose` defaulting to each `ComponentSpec.home` of the interface's hardware
    folder; returns the last state read."""
    if routine is not None:
        return routine(hw)
    if pose is None:
        folder = getattr(hw, "hardware", None)
        if folder is None:
            raise ValueError("home() needs a pose: this interface was not built from a hardware folder (no ComponentSpec.home)")
        pose = {spec.name: spec.home for spec in folder.flat().components if spec.name in hw.joint_names}
    return _ramp(hw, dict(pose), speed)


def set_config(hw: Any, **values: Any) -> dict[str, Any]:
    """`hw.configure(**values)`: validate -> set -> read back; returns the read back."""
    return hw.configure(**values)


# ------------------------------------------------------------------------------------------------------------ internals


def _ramp(hw: Any, targets: Mapping[str, float], speed: float) -> ServoState:
    speed = float(speed)
    if not (math.isfinite(speed) and speed > 0.0):
        raise ValueError(f"speed must be finite and > 0 (SI per s), got {speed!r}")
    names = _names(hw, list(targets))
    state = hw.read()
    start = _positions(state, names)
    goal = np.array([float(targets[name]) for name in names])
    if not np.all(np.isfinite(goal)):
        raise ValueError(f"targets must be finite, got {dict(targets)}")
    span = goal - start
    step = speed * hw.period_s
    # WHY the 1e-12 slack: 0.1 / (0.5 * 0.01) is 20.000000000000004 in floats, which must be 20 steps, not 21.
    steps = math.ceil(float(np.max(np.abs(span))) / step - 1e-12) if len(names) else 0
    velocity = np.zeros(len(names)) if steps == 0 else span / (steps * hw.period_s)
    for k in range(1, steps + 1):
        hw.write(_command(names, start + span * (k / steps), velocity, "position"))
        state = hw.read()
    hw.write(_command(names, goal, np.zeros(len(names)), "position"))  # the hold
    return hw.read()


def _mode(hw: Any, joints: Iterable[str] | str | None, mode: str) -> ServoCommand:
    names = _names(hw, joints)
    # NaN position = no target; a stop / brake row's targets are ignored anyway (ServoCommand.mode)
    command = _command(names, np.full(len(names), np.nan), None, mode)
    hw.write(command)
    return command


def _command(names: tuple[str, ...], position: np.ndarray, velocity: np.ndarray | None, mode: str) -> ServoCommand:
    return ServoCommand(name=names, position=np.asarray(position, dtype=float), velocity=velocity,
                        mode=(mode,) * len(names))


def _names(hw: Any, joints: Iterable[str] | str | None) -> tuple[str, ...]:
    if joints is None:
        return tuple(hw.joint_names)
    names = (joints,) if isinstance(joints, str) else tuple(joints)
    unknown = [name for name in names if name not in hw.joint_names]
    if unknown:
        raise KeyError(f"no joint {unknown} on this interface; its joints are {list(hw.joint_names)}")
    return names


def _positions(state: ServoState, names: Iterable[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(state.name)}
    try:
        return np.array([float(state.position[index[name]]) for name in names])
    except KeyError as missing:
        raise KeyError(f"the state read has no joint {missing}; it has {list(state.name)}") from None


__all__ = ["brake", "disable", "enable", "home", "jog", "set_config", "zero"]
