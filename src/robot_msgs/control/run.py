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
"""

from __future__ import annotations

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

    @property
    def writes(self) -> int:
        return len(self.states) - 1


def run_sequence(hw: Any, sequence: JointCommandSequence, *, controller: JointCommandController | None = None,
                 max_seconds: float | None = None, on_tick: Callable[[Any, Any], None] | None = None) -> SequenceRun:
    """Play `sequence` on `hw` (a HardwareInterface, or anything with read / write / joint_names / period_s): submit it, then
    read, tick, write, read ... while the controller is executing. `controller` None builds a JointCommandController over
    hw's joints with its default followers. `max_seconds` caps the loop on the state's clock (None: the sequence's own
    Condition timeouts end it). `on_tick(tick, state)` sees each tick and the state read after its write. The caller opened `hw`
    and closes it."""
    controller = controller if controller is not None else JointCommandController(tuple(hw.joint_names))
    goal = controller.submit(sequence)
    out = SequenceRun(name=sequence.name, status="", result=None)
    state = hw.read()
    out.states.append(state)
    began = float(state.header.stamp)
    while controller.status == "executing":
        if max_seconds is not None and float(state.header.stamp) - began > max_seconds:
            out.status, out.result = "timeout", controller.result(goal)
            return out
        tick = controller.tick(state, hw.period_s)
        hw.write(tick.command, tick.defines)
        step = tick.log.get("step")
        if step and (not out.steps or out.steps[-1][1] != step):
            out.steps.append((float(state.header.stamp), str(step)))
        state = hw.read()
        out.states.append(state)
        if on_tick is not None:
            on_tick(tick, state)
    out.status, out.result = str(controller.status), controller.result(goal)
    return out


__all__ = ["SequenceRun", "run_sequence"]
