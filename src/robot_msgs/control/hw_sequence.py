"""Static plans for joint motion, acquisition, gripping, and device settings."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal

from dataclass_values import Value

from robot_msgs._core import FrozenDict, Msg, set_field
from robot_msgs.behavior.bt_state import _frozen_json
from robot_msgs.control.joint_command import JointCommandSequence, Settled
from robot_msgs.control.primitives import Command, Condition
from robot_msgs.control.trigger import ConveyorCommand, Emit, WaitFor
from robot_msgs.sensor.capture import Capture

JOINTS, CAMERA, GRIPPER = "joints", "camera", "gripper"
# 0.14 (PEP 0002): a belt, a signal publisher (a detector over a camera stream, an encoder) and a named trigger channel.
CONVEYOR, SENSOR, TRIGGER = "conveyor", "sensor", "trigger"
DeviceKind = Literal["joints", "camera", "gripper", "conveyor", "sensor", "trigger"]
DEVICE_KINDS = (JOINTS, CAMERA, GRIPPER, CONVEYOR, SENSOR, TRIGGER)


@dataclass(frozen=True, eq=False, repr=False)
class GripperCommand(Msg):
    """Block until the gripper applies the requested aperture (m) and effort cap (N)."""

    width: float
    max_effort: float

    def __post_init__(self) -> None:
        for name in ("width", "max_effort"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"GripperCommand.{name} must be finite and non-negative")
            set_field(self, name, value)


@dataclass(frozen=True, eq=False, repr=False)
class Configure(Msg):
    """Set one named setting through the addressed device's configure channel."""

    key: str
    value: object

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("Configure.key must be a non-empty string")
        value = self.value.value if isinstance(self.value, Value) else self.value
        set_field(self, "value", _frozen_json(value, "Configure.value"))


HwMessage = JointCommandSequence | Capture | GripperCommand | Configure | ConveyorCommand | WaitFor | Emit
_MESSAGE_TYPES = (JointCommandSequence, Capture, GripperCommand, Configure, ConveyorCommand, WaitFor, Emit)
_KIND_FOR = {
    JointCommandSequence: JOINTS, Capture: CAMERA, GripperCommand: GRIPPER, ConveyorCommand: CONVEYOR, Emit: TRIGGER,
}
# WHY these are skipped when a capture looks back for its settled joint sequence: they never move the arm, so an
# arm that settled before a belt jog and a detector wait is still settled at the capture (0.14).
_ARM_NEUTRAL = (ConveyorCommand, WaitFor, Emit)
_MOVING_MODES = {"position", "move_by", "velocity", "follow", "effort", "effort_ramp", "excite", "relay"}


@dataclass(frozen=True, eq=False, repr=False)
class HwStep(Msg):
    """One typed message to one named device."""

    address: str
    message: HwMessage

    def __post_init__(self) -> None:
        if not isinstance(self.address, str) or not self.address.strip():
            raise ValueError("HwStep.address must be a non-empty string")
        if type(self.message) not in _MESSAGE_TYPES:
            raise TypeError(f"HwStep.message does not accept {type(self.message).__name__}")


@dataclass(frozen=True, eq=False, repr=False)
class HwCommandSequence(Msg):
    """A flat, ordered program. Each step finishes before its successor starts."""

    devices: Mapping[str, DeviceKind]
    steps: tuple[HwStep, ...]
    name: str = ""

    def __post_init__(self) -> None:
        for address, kind in self.devices.items():
            if not isinstance(address, str) or not address.strip():
                raise ValueError("HwCommandSequence.devices keys must be non-empty strings")
            if kind not in DEVICE_KINDS:
                raise ValueError(f"device {address!r}: unknown kind {kind!r}")
        steps = tuple(self.steps)
        if any(type(step) is not HwStep for step in steps):
            raise TypeError("HwCommandSequence.steps must contain HwStep records")
        set_field(self, "devices", FrozenDict(self.devices))
        set_field(self, "steps", steps)
        set_field(self, "name", str(self.name))


def summarize(plan: HwCommandSequence) -> str:
    """Display the resolved kind and message in execution order."""
    lines = [plan.name or "Hardware command sequence"]
    for index, step in enumerate(plan.steps, start=1):
        message = step.message
        if isinstance(message, JointCommandSequence):
            detail = f"{message.name or 'joint sequence'} ({len(message.primitives)} primitives)"
        elif isinstance(message, WaitFor):
            guards = f" {message.mode} ".join(_guard_text(guard) for guard in message.until)
            label = f"wait {message.name}" if message.name else "wait"
            detail = f"{label} until {guards} (timeout {message.timeout_s:g} s)"
        else:
            detail = repr(message)
        lines.append(f"{index}. {step.address} [{plan.devices.get(step.address, 'undeclared')}] {detail}")
    return "\n".join(lines)


def _guard_text(guard: object) -> str:
    if hasattr(guard, "op"):
        return f"{guard.signal} {guard.op} {guard.threshold:g}"
    return f"|Δ{guard.signal}| >= {guard.at_least:g}"


def signal_address(signal: str, devices: Mapping[str, str]) -> str | None:
    """The declared device a ``"<device>/<name>"`` signal belongs to (the longest matching address), or None."""
    owners = [address for address in devices if signal.startswith(address + "/")]
    return max(owners, key=len) if owners else None


def _settle_routes(sequence: JointCommandSequence) -> tuple[tuple[Settled, ...], ...]:
    """Every permitted way to complete the final guard, each with a settle on the moving joints."""
    primitives = sequence.primitives
    final = primitives[-1]
    if not isinstance(final, Condition):
        return ()
    settled = tuple(
        predicate for predicate in final.until if isinstance(predicate, Settled) and predicate.joints
    )
    required = {
        joint.joint for step in primitives if isinstance(step, Command)
        for joint in step.commands if joint.mode in _MOVING_MODES
    }
    if final.mode == "any":
        # WHY check each route: an elapsed timeout in an OR can complete while the arm is moving.
        if len(settled) != len(final.until) or any(not required <= set(p.joints) for p in settled):
            return ()
        return tuple((predicate,) for predicate in settled)
    covered = {joint for predicate in settled for joint in predicate.joints}
    return (settled,) if settled and required <= covered else ()


def _joint_problems(
    sequence: JointCommandSequence, description: object, context: str
) -> Iterator[tuple[str, str]]:
    # Imports stay lazy because trajectory uses control's ServoCommand and ServoState.
    from robot_msgs.trajectory import (
        JointLimits,
        JointTrajectory,
        ServoCommandTrajectory,
        joint_limit_violations,
    )

    if isinstance(description, JointLimits):
        limits = description
    else:
        limits = getattr(description, "joint_limits", None)
        if callable(limits):
            limits = limits()
    if not isinstance(limits, JointLimits):
        yield "limits", f"{context}: description must supply JointLimits"
        return
    indices = {name: i for i, name in enumerate(limits.joint_names)}
    for name in sequence.joints:
        if name not in indices:
            yield "joint_limit", f"{context}: no limits entry for joint {name!r}"
    for primitive in sequence.primitives:
        if not isinstance(primitive, Command):
            continue
        for command in primitive.commands:
            name = command.joint
            if name not in indices:
                continue
            index = indices[name]
            low = -math.inf if limits.min_position is None else limits.min_position[index]
            high = math.inf if limits.max_position is None else limits.max_position[index]
            velocity = math.inf if limits.max_velocity is None else limits.max_velocity[index]
            effort = math.inf if limits.max_effort is None else limits.max_effort[index]
            if command.position is not None and not low <= command.position <= high:
                yield "joint_limit", f"{context}: {name} position {command.position:g} outside [{low:g}, {high:g}]"
            speed = command.speed if command.speed is not None else command.velocity
            if speed is not None and not abs(speed) <= velocity:
                yield "joint_limit", f"{context}: {name} speed {speed:g} exceeds {velocity:g}"
            cap = command.max_effort
            if cap is None:
                # Pure effort modes give the requested bound even without an explicit drive cap.
                if command.mode == "effort":
                    cap = abs(command.feedforward_effort)
                elif command.mode == "effort_ramp":
                    cap = command.limit
                elif command.mode == "excite":
                    cap = command.excitation.amplitude
                elif command.mode == "relay":
                    cap = max(map(abs, command.levels))
            if cap is not None and not cap <= effort:
                yield "joint_limit", f"{context}: {name} effort cap {cap:g} exceeds {effort:g}"
            if command.mode in ("move_by", "velocity") and (math.isfinite(low) or math.isfinite(high)):
                yield "joint_limit", f"{context}: {name} {command.mode} needs a measured start to verify position bounds"
            if command.mode == "follow":
                trajectory = command.trajectory
                if not isinstance(trajectory, (JointTrajectory, ServoCommandTrajectory)):
                    yield "joint_limit", f"{context}: cannot check trajectory type {type(trajectory).__name__}"
                    continue
                trajectory = trajectory.select((name,))
                if isinstance(trajectory, ServoCommandTrajectory):
                    if cap is None and trajectory.max_effort is not None:
                        peak = max((value for value in trajectory.max_effort[:, 0] if value > effort), default=None)
                        if peak is not None:
                            yield "joint_limit", f"{context}: {name} tape effort cap {peak:g} exceeds {effort:g}"
                    trajectory = JointTrajectory(
                        joint_names=(name,), t=trajectory.t, positions=trajectory.positions,
                        velocities=trajectory.velocities, effort=trajectory.feedforward_effort,
                    )
                for violation in joint_limit_violations(trajectory, limits):
                    yield "joint_limit", f"{context}: follow {violation}"


def check(plan: HwCommandSequence, description: object = None) -> list[tuple[str, str]]:
    """Check address, kind, capture tags and settle routes before any I/O.

    Supply JointLimits or a description with joint_limits() for position, speed, effort and
    trajectory checks. A multi-arm plan can supply descriptions by device address. None checks
    only the plan's structure, as used by the runner before binding device channels.
    """
    errors = []
    tags = set()
    has_joints = JOINTS in plan.devices.values()
    previous = None
    running: dict[str, int] = {}  # conveyor address -> step index that left it running
    for index, step in enumerate(plan.steps, start=1):
        message = step.message
        context = f"step {index} ({step.address})"
        if step.address not in plan.devices:
            errors.append(("address", f"{context}: undeclared device"))
        expected = _KIND_FOR.get(type(message))
        if expected is not None and step.address in plan.devices and plan.devices[step.address] != expected:
            errors.append(("kind", f"{context}: {type(message).__name__} needs device kind {expected!r}"))
        if isinstance(message, ConveyorCommand):
            if message.mode == "run" and message.velocity != 0.0:
                running[step.address] = index
            else:
                running.pop(step.address, None)
        if isinstance(message, WaitFor):
            for signal in message.signals:
                if signal_address(signal, plan.devices) is None:
                    errors.append(("signal", f"{context}: signal {signal!r} names no declared device"))
        if isinstance(message, Capture):
            if message.tag in tags:
                errors.append(("capture_tag", f"{context}: duplicate tag {message.tag!r}"))
            tags.add(message.tag)
            if has_joints and not (
                previous is not None
                and plan.devices.get(previous.address) == JOINTS
                and isinstance(previous.message, JointCommandSequence)
                and _settle_routes(previous.message)
            ):
                errors.append(("capture_settle", f"{context}: capture must directly follow a settled joint sequence"))
        if isinstance(message, JointCommandSequence) and description is not None:
            source = description.get(step.address) if isinstance(description, Mapping) else description
            errors.extend(_joint_problems(message, source, context))
        if not isinstance(message, _ARM_NEUTRAL):
            previous = step
    for address, index in running.items():
        errors.append(("conveyor_running", f"step {index} ({address}): the plan ends with the belt still running"))
    return errors
