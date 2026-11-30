"""Settled(measure="position"): settled = the position's spread over the last `dwell` s stays within speed x dwell.

WHY (the first real run of the stock pendulum homing, CAN 11, 2026-11-30 02:30Z, homing_agent run real1129a): the pendulum hung
dead still (60 s inside 3 encoder counts, 0.011 deg peak to peak) but the board's per-tick velocity is white noise of 0.33 deg/s
(sigma), so `|velocity| <= 0.05 deg/s` held for at most 3 ticks in a row and Settled(speed=0.05 deg/s, dwell=1 s) never fired:
"timeout: step 'hang' was not done within 60.00 s". The fixture is the first 10 s of that hang, as recorded.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from robot_msgs.control import (
    Condition, JointCommandController, JointCommandSequence, JointCommandStep, JointCommandSequenceController,
    JointCommand, ServoState, Settled,
)
from robot_msgs.sensor import JointState

DEG = math.pi / 180.0
HANG = np.load(Path(__file__).parent / "fixtures" / "can11_limp_hang_real1129a.npz")
SPEED, DWELL = 0.05 * DEG, 1.0  # HomePendulumBottom's settle


def play(predicate, q, qd, dt=0.01):
    """Tick a one-condition sequence over (q, qd); the tick index it finished on, else None."""
    controller = JointCommandController(("hinge",))
    goal = controller.submit(JointCommandSequence(joint_names=("hinge",), steps=(Condition(predicate, timeout=1e6),)))
    for index, (position, velocity) in enumerate(zip(q, qd, strict=True)):
        controller.tick(ServoState(name=("hinge",), position=[float(position)], velocity=[float(velocity)]), dt)
        result = controller.result(goal)
        if result is not None:
            assert result.status == "done", result.reason
            return index
    return None


def test_the_real_hang_never_settles_by_per_tick_velocity():
    # the failure, reproduced from the recording: the ruler can fail
    assert play(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL), HANG["q"], HANG["qd"]) is None


def test_the_real_hang_settles_by_position_spread_after_one_dwell():
    done = play(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL, measure="position"), HANG["q"], HANG["qd"])
    assert done is not None and done * 0.01 == pytest.approx(DWELL, abs=0.02)


@pytest.mark.parametrize("speed_factor", [2.0, 1.2])
def test_a_joint_creeping_faster_than_speed_never_settles_by_position(speed_factor):
    t = np.arange(1000) * 0.01
    q = speed_factor * SPEED * t
    assert play(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL, measure="position"), q, np.zeros_like(q)) is None
    slower = 0.8 * SPEED * t
    assert play(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL, measure="position"), slower, np.zeros_like(q)) is not None


def test_a_swing_larger_than_the_spread_never_settles_even_with_clean_zero_velocity_readings():
    t = np.arange(2000) * 0.01
    q = 0.2 * DEG * np.sin(2 * math.pi * t / 1.3)  # 0.4 deg peak to peak, a 1.3 s period: never inside 0.05 deg
    assert play(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL, measure="position"), q, np.zeros_like(q)) is None


def test_measure_round_trips_defaults_to_velocity_and_refuses_unknown():
    assert Settled(joints=("j",), speed=0.1, dwell=1.0).measure == "velocity"
    by_position = Settled(joints=("j",), speed=0.1, dwell=1.0, measure="position")
    assert Settled.from_dict(by_position.to_dict()).measure == "position"
    with pytest.raises(ValueError, match="measure"):
        Settled(joints=("j",), speed=0.1, dwell=1.0, measure="acceleration")


def test_the_step_controller_reads_position_spread_too():
    def run(predicate):
        controller = JointCommandSequenceController(JointCommandSequence(joint_names=("hinge",), steps=(
            JointCommandStep(name="hang", commands=(JointCommand(joint="hinge", mode="limp"),), done_when=(predicate,), timeout=1e6),)))
        for index, (position, velocity) in enumerate(zip(HANG["q"], HANG["qd"], strict=True)):
            controller.tick(JointState(name=("hinge",), position=[float(position)], velocity=[float(velocity)]), 0.01)
            if controller.status != "running":
                return index if controller.status == "done" else None
        return None

    assert run(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL)) is None
    assert run(Settled(joints=("hinge",), speed=SPEED, dwell=DWELL, measure="position")) is not None
