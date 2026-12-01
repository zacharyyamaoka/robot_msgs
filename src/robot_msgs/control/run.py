"""run_sequence: the one generic executor. A JointCommandController ticked on a HardwareInterface until the sequence ends.

    run = run_sequence(hw, sequence)          # submit, then read -> tick -> write -> read ... while executing
    run.status, run.result, run.states        # "done" | "fault", the controller's result, every state read (truth on sim)

WHY one loop, here (Zach, Daily Note 2026-11-28): "All of our skills basically will output a static description, they output like a
policy and then we pass that to the controllers or directly to the hardware interface... So all the skills become like these pure
functional things, very lightweight. They don't need to know about the hardware interface... If you want behavioral changes at the
top level, that's the behavior tree... lower level behavior, that's why I have the joint controller. This is a classic tiered
architecture." A skill returns a JointCommandSequence; this plays it. The loop is the one in this package's HardwareInterface docstring
and the Joint Command Controller track's bringup/run.py (joint_command_controller_agent), lifted here so every caller (sim2real's
calibration, a bring-up script, a rack executor) plays a sequence the same way instead of each keeping a copy.

WHY paced on real (2026-11-28, the real CAN 11 pendulum homing): the controller advances its clock by `hw.period_s` per tick, but a
real board's read returns in ~1-2 ms, so an unpaced loop played every planned move ~5x fast and cut every Settled dwell ~5x short (the
first real attempt needed a script-level pacing wrapper). A backend that is not `simulated`, or says `wall_clock = True` (a twin that
runs in real time), is read on its `period_s` grid; a stall re-anchors the grid, never bursts to catch up. A simulated backend's clock
IS the tick, so it is never paced and sim runs as fast as the CPU.

WHY a backend may play the whole plan (0.12; Zach, Daily Note 2026-11-30, "# hardware interfaces.": "add a mock interface ... control
like the run time ... simulate realtiy really fast to verify the behaviour level things"): ticked once per period, a simulated backend
runs at the controller's speed, about 10^2 x real time on the kinematic plant (hardware_interface_agent, 2026-11-30). A mock that knows
how a plan ends (sim2real MockConfig: state = command) jumps its clock there instead. So before ticking, run_sequence asks
`hw.backend.play_sequence(hw, sequence, max_seconds=...)`; a `SequenceRun` back is the run, None means "tick it as usual". It is only
asked when nothing needs the ticks: no caller `controller`, no `on_tick`, not paced. The HardwareBackend protocol is unchanged (an
optional method, like `supports_heat`), so every other backend and every caller's code stay as they were.

WHY run_hw_sequence also plays belt moves and trigger waits (0.14, PEP 0002; Zach, 2026-12-01): "keep the skill simpler: it
outputs the static description and our more general hwCommandController executes it ... you just need to extend it to deal
with triggers." A `ConveyorCommand` goes to the device's ``convey(command)``; a ``run`` returns at once, so the belt keeps
moving while a `WaitFor` polls ``signals()`` on the devices its guards name, until they hold, a ``fail_when`` guard holds, or
``timeout_s`` passes on the runner's `clock`. Any belt the plan left running is stopped when a step fails.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from robot_msgs.control.hardware_interface import BackendUnavailable
from robot_msgs.control.hw_sequence import (
    CONVEYOR, TRIGGER, Configure, GripperCommand, HwCommandSequence, _settle_routes, check, signal_address,
)
from robot_msgs.control.joint_command import JointCommandSequence
from robot_msgs.control.joint_command_controller import JointCommandController, JointCommandResult
from robot_msgs.control.primitives import Command
from robot_msgs.control.recording import CaptureRecord, ConfigurationRecord, Recording, TriggerRecord
from robot_msgs.control.servo_command import ServoCommand
from robot_msgs.control.servo_state import ServoState
from robot_msgs.control.trigger import ConveyorCommand, Emit, WaitFor
from robot_msgs.sensor.capture import Capture


@dataclass
class SequenceRun:
    """One sequence played to its end: `status` the controller's ("done" | "fault", or "timeout" when `max_seconds` of the state's
    own clock ran out first), its `result`, every state read (the first before any write), the step names as they started."""

    name: str
    status: str
    result: JointCommandResult | None
    states: list[ServoState] = field(default_factory=list)
    steps: list[tuple[float, str]] = field(default_factory=list)  # (state stamp s, step name) each time it changes
    pace: dict[str, Any] = field(default_factory=dict)  # {"paced", "period_s", "late": reads past their slot, "max_late_s"}

    @property
    def writes(self) -> int:
        return len(self.states) - 1


def paced(hw: Any) -> bool:
    """Whether `hw` runs in wall-clock time (module WHY): not `simulated`, or `wall_clock` set on it or its backend."""
    if not bool(getattr(hw, "simulated", True)):
        return True
    return bool(getattr(hw, "wall_clock", False) or getattr(getattr(hw, "backend", None), "wall_clock", False))


def run_sequence(hw: Any, sequence: JointCommandSequence, *, controller: JointCommandController | None = None,
                 max_seconds: float | None = None, on_tick: Callable[[Any, Any], None] | None = None, pace: bool | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> SequenceRun:
    """Play `sequence` on `hw` (a HardwareInterface, or anything with read / write / joint_names / period_s): submit it, then
    read, tick, write, read ... while the controller is executing. `controller` None builds a JointCommandController over
    hw's joints with its default followers. `max_seconds` caps the loop on the state's clock (None: the sequence's own
    Condition timeouts end it). `on_tick(tick, state)` sees each tick and the state read after its write. `pace` None = `paced(hw)`
    (module WHY): each read after the first waits for its slot on the `hw.period_s` grid; `clock` / `sleep` are for tests. The
    caller opened `hw` and closes it. Heat plans require `supports_heat = True` on `hw.backend` (or on a duck-typed `hw` itself).
    The runner checks this before I/O and explicitly stops heating joints if interrupted while current is active."""
    requires_heat = any(
        command.mode == "heat"
        for step in sequence.primitives
        if isinstance(step, Command)
        for command in step.commands
    )
    if requires_heat:
        backend = getattr(hw, "backend", hw)
        if getattr(backend, "supports_heat", False) is not True:
            raise BackendUnavailable(f"{type(backend).__name__} does not support heat (d-axis current)")
    pacing = paced(hw) if pace is None else bool(pace)
    if controller is None and on_tick is None and not pacing:
        play = getattr(getattr(hw, "backend", hw), "play_sequence", None)  # module WHY: a backend that plays whole plans
        played = play(hw, sequence, max_seconds=max_seconds) if callable(play) else None
        if played is not None:
            return played
    controller = controller if controller is not None else JointCommandController(tuple(hw.joint_names))
    period = float(hw.period_s)
    goal = controller.submit(sequence)
    out = SequenceRun(name=sequence.name, status="", result=None, pace={"paced": pacing, "period_s": period, "late": 0, "max_late_s": 0.0})
    slot = clock() if pacing else 0.0
    state = hw.read()
    out.states.append(state)
    began = float(state.header.stamp)

    def wait_for_slot() -> None:
        nonlocal slot
        slot += period
        now = clock()
        if now < slot:
            sleep(slot - now)
            return
        late = now - slot
        if late > 0.0:
            out.pace["late"] += 1
            out.pace["max_late_s"] = max(out.pace["max_late_s"], late)
        if late > period:  # a stall: re-anchor the grid here, never burst reads to catch up
            slot = now

    heating: tuple[str, ...] = ()
    try:
        while controller.status == "executing":
            if max_seconds is not None and float(state.header.stamp) - began > max_seconds:
                out.status, out.result = "timeout", controller.result(goal)
                return out
            tick = controller.tick(state, hw.period_s)
            pending_heat = heating
            if requires_heat:
                currents = tick.command.d_axis_current
                pending_heat = () if currents is None else tuple(
                    name for name, current in zip(tick.command.name, currents) if math.isfinite(current)
                )
                # WHY track both until write succeeds: a failing backend write may have applied
                # only part of the old or new command.
                heating = tuple(dict.fromkeys((*heating, *pending_heat)))
            hw.write(tick.command, tick.defines)
            heating = pending_heat
            step = tick.log.get("step")
            if step and (not out.steps or out.steps[-1][1] != step):
                out.steps.append((float(state.header.stamp), str(step)))
            if pacing:
                wait_for_slot()
            state = hw.read()
            out.states.append(state)
            if on_tick is not None:
                on_tick(tick, state)
    finally:
        if heating:
            hw.write(ServoCommand(
                name=heating, position=[math.nan] * len(heating), mode=("stop",) * len(heating)
            ), {})
    out.status, out.result = str(controller.status), controller.result(goal)
    return out


def _channel(device: Any, name: str):
    method = getattr(device, name, None)
    if name in ("capture", "grip", "convey", "signals") and not callable(method):
        method = getattr(getattr(device, "backend", None), name, None)
    if not callable(method):
        raise TypeError(f"device does not implement {name}")
    return method


def _admission_error(devices: Mapping[str, Any], plan: HwCommandSequence) -> str:
    problems = check(plan)
    if problems:
        return "; ".join(why for _, why in problems)
    for step in plan.steps:
        message = step.message
        # WHY a trigger channel may be unbound: the runner itself counts and records emitted triggers.
        if plan.devices.get(step.address) == TRIGGER and step.address not in devices:
            continue
        if step.address not in devices:
            return f"device {step.address!r} is not connected"
        device = devices[step.address]
        try:
            if isinstance(message, WaitFor):
                for signal in message.signals:
                    address = signal_address(signal, plan.devices)
                    if plan.devices[address] == TRIGGER and address not in devices:
                        continue
                    if address not in devices:
                        return f"device {address!r} (signal {signal!r}) is not connected"
                    if plan.devices[address] != TRIGGER:
                        _channel(devices[address], "signals")
            elif isinstance(message, Emit):
                pass
            elif isinstance(message, JointCommandSequence):
                _channel(device, "read")
                _channel(device, "write")
                unknown = set(message.joints) - set(device.joint_names)
                if unknown:
                    return f"device {step.address!r} has no joints {sorted(unknown)}"
                period = float(device.period_s)
                if not math.isfinite(period) or period <= 0:
                    return f"device {step.address!r} has an invalid joint period"
            else:
                channel = {
                    Capture: "capture", GripperCommand: "grip", Configure: "configure", ConveyorCommand: "convey",
                }[type(message)]
                _channel(device, channel)
        except (AttributeError, TypeError, ValueError) as error:
            return f"device {step.address!r}: {error}"
    return ""


def _settle_residual(sequence: JointCommandSequence, state: ServoState) -> float:
    velocities = {} if state.velocity is None else dict(zip(state.name, state.velocity, strict=True))
    residuals = []
    for route in _settle_routes(sequence):
        speeds = [
            (abs(float(velocities.get(joint, math.inf))), predicate.speed)
            for predicate in route for joint in predicate.joints
        ]
        if all(math.isfinite(speed) and speed <= limit for speed, limit in speeds):
            residuals.append(max(speed for speed, _ in speeds))
    if not residuals:
        raise ValueError("arm did not remain settled at capture")
    return min(residuals)


class _Triggers:
    """The runner's view of named signals: device ``signals()`` plus the counts of triggers it emitted."""

    def __init__(self, devices: Mapping[str, Any], plan: HwCommandSequence):
        self.devices = devices
        self.plan = plan
        self.emitted: dict[str, float] = {}

    def read(self, names: tuple[str, ...]) -> dict[str, float]:
        out: dict[str, float] = {}
        for address in dict.fromkeys(signal_address(name, self.plan.devices) for name in names):
            out.update(self.read_device(address))
        return out

    def read_device(self, address: str) -> dict[str, float]:
        out = {name: count for name, count in self.emitted.items() if name.startswith(address + "/")}
        device = self.devices.get(address)
        if device is not None and (self.plan.devices[address] != TRIGGER or callable(getattr(device, "signals", None))):
            out.update({f"{address}/{key}": float(value) for key, value in dict(_channel(device, "signals")()).items()})
        return out

    def conveyors(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for address, kind in self.plan.devices.items():
            device = self.devices.get(address)
            if kind == CONVEYOR and device is not None and callable(getattr(device, "signals", None)):
                out.update(self.read_device(address))
        return out


def _wait(message: WaitFor, triggers: _Triggers, clock: Callable[[], float], sleep: Callable[[float], None]):
    """Poll until `message` holds, fails or times out: (outcome, stamp, signals, why)."""
    began = clock()
    start = triggers.read(message.signals)
    signals = start
    while True:
        now = clock()
        guard = message.failed(signals, start)
        if guard is not None:
            return "failed", now, signals, f"fail_when {guard.signal} held"
        if message.satisfied(signals, start):
            return "fired", now, signals, ""
        if now - began >= message.timeout_s:
            seen = ", ".join(f"{name}={signals[name]:.4g}" for name in message.signals if name in signals) or "no signals"
            return "timeout", now, signals, f"timed out after {message.timeout_s:g} s ({seen})"
        sleep(message.poll_s)
        signals = triggers.read(message.signals)


def run_hw_sequence(devices: Mapping[str, Any], plan: HwCommandSequence, *,
                    clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> Recording:
    """Run a mixed plan on already-open devices and keep evidence through the first failure.

    Cameras supply a blocking capture() returning a stamped frame, and grippers supply a
    blocking grip(GripperCommand). Either channel may live on a HardwareInterface's backend.
    Settings always go through the interface's configure() readback contract. Conveyors supply
    convey(ConveyorCommand) (a ``run`` returns at once, the rest block) and may supply signals();
    sensors supply signals() -> {name: float} for `WaitFor` guards (module WHY). `clock` / `sleep`
    time the waits; a simulated world passes its own so a sweep runs faster than real time.
    """
    reason = _admission_error(devices, plan)
    if reason:
        return Recording(status="aborted", reason=reason)
    captures = {}
    configurations = []
    runs = []
    trigger_log: list[TriggerRecord] = []
    triggers = _Triggers(devices, plan)
    settings: dict[str, dict[str, object]] = {}
    running: set[str] = set()  # conveyors this run left moving, stopped if a step fails
    previous_joints = None

    def stop_running() -> None:
        for address in sorted(running):
            try:
                _channel(devices[address], "convey")(ConveyorCommand.stop())
            except Exception:  # noqa: BLE001 - keep the first failure as the reason; try every belt
                pass
        running.clear()

    try:
        for index, step in enumerate(plan.steps, start=1):
            device = devices.get(step.address)
            message = step.message
            try:
                if isinstance(message, WaitFor):
                    outcome, stamp, signals, why = _wait(message, triggers, clock, sleep)
                    trigger_log.append(TriggerRecord(message.name or f"step {index}", index, stamp, outcome, signals))
                    if outcome == "failed" or (outcome == "timeout" and message.on_timeout == "abort"):
                        raise TimeoutError(f"wait {message.name!r} {why}" if message.name else f"wait {why}")
                elif isinstance(message, Emit):
                    name = f"{step.address}/{message.name}"
                    triggers.emitted[name] = triggers.emitted.get(name, 0.0) + 1.0
                    if device is not None and callable(getattr(device, "emit", None)):
                        device.emit(message.name, dict(message.payload))
                    trigger_log.append(TriggerRecord(
                        message.name, index, clock(), "emitted", triggers.conveyors(), message.payload,
                    ))
                elif isinstance(message, ConveyorCommand):
                    if _channel(device, "convey")(message) is False:
                        raise RuntimeError("conveyor refused the command")
                    if message.mode == "run" and message.velocity != 0.0:
                        running.add(step.address)
                    else:
                        running.discard(step.address)
                elif isinstance(message, Capture):
                    joint_state = residual = None
                    if previous_joints is not None:
                        previous_plan, state = previous_joints
                        residual = _settle_residual(previous_plan, state)
                        joint_state = state.joint_state()
                    belt = triggers.conveyors()
                    frame = _channel(device, "capture")()
                    stamp = getattr(getattr(frame, "header", None), "stamp", None)
                    if stamp is None:
                        stamp = joint_state.header.stamp if joint_state is not None else clock()
                    captures[message.tag] = CaptureRecord(
                        frame, joint_state, float(stamp), residual, settings.get(step.address, {}), belt,
                    )
                    previous_joints = None
                elif isinstance(message, Configure):
                    readback = _channel(device, "configure")(**{message.key: message.value})
                    if message.key not in readback:
                        raise ValueError(f"configure did not read back {message.key!r}")
                    configuration = ConfigurationRecord(step.address, message.key, readback)
                    configurations.append(configuration)
                    settings.setdefault(step.address, {}).update(configuration.readback)
                    previous_joints = None
                elif isinstance(message, GripperCommand):
                    if _channel(device, "grip")(message) is False:
                        raise RuntimeError("gripper refused the command")
                    previous_joints = None
                else:
                    run = run_sequence(device, message)
                    runs.append(run)
                    if run.status != "done" or run.result is None or run.result.status != "done":
                        detail = getattr(run.result, "reason", None) or run.status
                        raise RuntimeError(f"joint sequence ended: {detail}")
                    previous_joints = message, run.states[-1]
            except Exception as error:
                stop_running()
                reason = f"step {index} ({step.address}, {type(message).__name__}): {error}"
                return Recording(captures, tuple(runs), "aborted", reason, tuple(configurations), tuple(trigger_log))
    except BaseException:  # an interrupt (Ctrl-C) never leaves a belt running
        stop_running()
        raise
    return Recording(captures, tuple(runs), configurations=tuple(configurations), triggers=tuple(trigger_log))


__all__ = ["SequenceRun", "paced", "run_sequence", "run_hw_sequence"]
