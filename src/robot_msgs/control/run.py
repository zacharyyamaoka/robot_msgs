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
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from robot_msgs.control.joint_command import JointCommandSequence
from robot_msgs.control.joint_command_controller import JointCommandController, JointCommandResult
from robot_msgs.control.servo_state import ServoState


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
    caller opened `hw` and closes it."""
    controller = controller if controller is not None else JointCommandController(tuple(hw.joint_names))
    period = float(hw.period_s)
    pacing = paced(hw) if pace is None else bool(pace)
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

    while controller.status == "executing":
        if max_seconds is not None and float(state.header.stamp) - began > max_seconds:
            out.status, out.result = "timeout", controller.result(goal)
            return out
        tick = controller.tick(state, hw.period_s)
        hw.write(tick.command, tick.defines)
        step = tick.log.get("step")
        if step and (not out.steps or out.steps[-1][1] != step):
            out.steps.append((float(state.header.stamp), str(step)))
        if pacing:
            wait_for_slot()
        state = hw.read()
        out.states.append(state)
        if on_tick is not None:
            on_tick(tick, state)
    out.status, out.result = str(controller.status), controller.result(goal)
    return out


__all__ = ["SequenceRun", "paced", "run_sequence"]
