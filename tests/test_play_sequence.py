"""run_sequence asks a backend that can play a whole plan to play it (0.12): the plan-level clock jump a mock backend needs.

    env -u VIRTUAL_ENV .venv/bin/python -m pytest -q tests/test_play_sequence.py      # from the robot_msgs checkout

WHY (Zach, Daily Note 2026-11-30, "# hardware interfaces."): "add a mock interface ... control like the run time ... simulate realtiy
really fast to verify the behaviour level things". A backend ticked once per period runs at the controller's speed (~10^2 x real
time on the kinematic plant); a mock that knows how a plan ends can jump its clock to that end. The skill code and the runner call
stay the same: run_sequence(hw, plan) asks the backend first, and ticks as before when it declines (returns None) or has no player.
"""

from __future__ import annotations

import numpy as np

from robot_msgs.control import HardwareInterface, JointCommandSequence, JointTable, Servo, ServoState, run_sequence
from robot_msgs.control.helpers import move_to, wait
from robot_msgs.control.joint_command_controller import JointCommandResult
from robot_msgs.control.run import SequenceRun
from robot_msgs.std import Header

TABLE = JointTable(bus="sim", joints={"hinge": Servo(can_id=1)})
PERIOD = 0.01
PLAN = JointCommandSequence(name="pick", steps=[move_to("hinge", 0.5, 1.0, 3.0), wait(0.25)])


class Loopback:
    simulated = True
    period_s = PERIOD

    def __init__(self) -> None:
        self.q, self.t, self.seq, self.writes = 0.0, 0.0, 0, 0

    def read(self) -> ServoState:
        self.seq += 1
        return ServoState(name=("sim#1",), position=np.array([self.q]), velocity=np.zeros(1), effort=np.zeros(1), seq=self.seq,
                          header=Header(stamp=self.t))

    def write(self, command, defines=None) -> None:
        self.writes += 1
        if np.isfinite(command.position[0]):
            self.q = float(command.position[0])
        self.t += PERIOD


class Player(Loopback):
    """Plays a plan in one call: jumps to t = 9 s, done."""

    def __init__(self, decline: bool = False) -> None:
        super().__init__()
        self.decline, self.played = decline, []

    def play_sequence(self, hw, sequence, *, max_seconds=None):
        self.played.append((sequence.name, max_seconds))
        if self.decline:
            return None
        first = hw.read()
        self.t, self.q = 9.0, 0.5
        return SequenceRun(name=sequence.name, status="done", result=JointCommandResult("done", "played"), states=[first, hw.read()],
                           pace={"paced": False, "period_s": PERIOD, "played": True})


def test_a_backend_that_plays_the_plan_ends_it_without_ticking():
    backend = Player()
    run = run_sequence(HardwareInterface(TABLE, backend=backend), PLAN, max_seconds=30.0)
    assert backend.played == [("pick", 30.0)]
    assert backend.writes == 0
    assert run.status == "done" and run.result.reason == "played" and run.pace["played"] is True
    assert run.states[-1].header.stamp == 9.0


def test_a_backend_that_declines_is_ticked_as_before():
    backend = Player(decline=True)
    run = run_sequence(HardwareInterface(TABLE, backend=backend), PLAN)
    assert backend.played == [("pick", None)]
    assert run.status == "done" and run.result.status == "done"
    assert backend.writes == len(run.states) - 1 > 50  # the 0.5 rad ramp at 1 rad/s alone is 50 ticks


def test_a_backend_without_a_player_is_ticked_as_before():
    backend = Loopback()
    run = run_sequence(HardwareInterface(TABLE, backend=backend), PLAN)
    assert run.status == "done" and backend.writes == run.writes > 50


def test_the_caller_who_watches_ticks_or_brings_a_controller_or_pacing_gets_the_tick_loop():
    from robot_msgs.control import JointCommandController

    for options in ({"on_tick": lambda tick, state: None}, {"controller": JointCommandController(("hinge",))}, {"pace": True,
                    "sleep": lambda s: None}):
        backend = Player()
        run = run_sequence(HardwareInterface(TABLE, backend=backend), PLAN, **options)
        assert backend.played == [] and run.status == "done" and backend.writes > 50, options
