"""run_sequence (the one generic executor) and the command-tape follow it plays (CommandFollower, gains passed through).

    env -u VIRTUAL_ENV /home/bam/robot_msgs/.venv/bin/python -m pytest -q /home/bam/robot_msgs/tests/test_run_sequence.py

WHY (Zach, Daily Note 2026-11-28): "the calibration skill should... output a joint command sequence, which we pass the joint command
controller... This is a classic tiered architecture." So a tape of ServoCommands, followed inside the JointCommandController, must
reach the servos exactly as written, row for row, gains included; and an ordinary JointTrajectory follow is unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from robot_msgs.control import (
    CommandFollower,
    Condition,
    FollowEnded,
    HardwareInterface,
    JointCommand,
    JointCommandSequence,
    JointTable,
    SampledFollower,
    Servo,
    ServoCommand,
    ServoState,
    default_follower,
    run_sequence,
)
from robot_msgs.control.primitives import Command
from robot_msgs.std import Header
from robot_msgs.trajectory import JointTrajectory, ServoCommandTrajectory

TABLE = JointTable(bus="sim", joints={"hinge": Servo(can_id=1)})
PERIOD = 0.01


class Loopback:
    """Servo-keyed: the next read is the last command's position; keeps every command written."""

    simulated = True
    period_s = PERIOD

    def __init__(self) -> None:
        self.q, self.t, self.seq, self.written = 0.0, 0.0, 0, []

    def read(self) -> ServoState:
        self.seq += 1
        return ServoState(name=("sim#1",), position=np.array([self.q]), velocity=np.zeros(1), effort=np.zeros(1), seq=self.seq,
                          header=Header(stamp=self.t))

    def write(self, command, defines=None) -> None:
        self.written.append(command)
        if np.isfinite(command.position[0]):
            self.q = float(command.position[0])
        self.t += PERIOD


def tape(rows: int = 40) -> ServoCommandTrajectory:
    t = np.arange(rows) * PERIOD
    commands = [ServoCommand(name=("hinge",), position=np.array([0.1 * math.sin(3 * s)]), velocity=np.array([0.3 * math.cos(3 * s)]),
                             feedforward_effort=np.array([0.01 * k]), stiffness=np.array([0.5 + 0.01 * k]), damping=np.array([0.02]),
                             max_effort=np.array([1.5]), header=Header(stamp=float(s))) for k, s in enumerate(t)]
    return ServoCommandTrajectory.from_servo_commands(commands)


def tape_sequence(trajectory) -> JointCommandSequence:
    return JointCommandSequence(joint_names=("hinge",), name="tape",
                                steps=(Command((JointCommand(joint="hinge", mode="follow", trajectory=trajectory),)),
                                       Condition((FollowEnded(1e9),))))


def test_default_follower_picks_by_trajectory_type():
    assert isinstance(default_follower(tape()), CommandFollower)
    path = JointTrajectory(joint_names=("hinge",), t=np.array([0.0, 1.0]), positions=np.array([[0.0], [1.0]]))
    assert isinstance(default_follower(path), SampledFollower)


def test_a_command_tape_reaches_the_servos_row_for_row_with_its_gains():
    trajectory = tape(40)
    backend = Loopback()
    run = run_sequence(HardwareInterface(TABLE, backend=backend), tape_sequence(trajectory))
    assert run.status == "done"
    assert run.writes == 40 and len(run.states) == 41 and len(backend.written) == 40
    for k, sent in enumerate(backend.written):
        for channel, column in (("position", "positions"), ("velocity", "velocities"), ("feedforward_effort", "feedforward_effort"),
                                ("stiffness", "stiffness"), ("damping", "damping"), ("max_effort", "max_effort")):
            assert float(getattr(sent, channel)[0]) == float(getattr(trajectory, column)[k][0]), (k, channel)
    assert [float(s.position[0]) for s in run.states[1:]] == [float(q[0]) for q in trajectory.positions]


def test_a_sampled_follow_still_goes_out_at_the_board_gains():
    path = JointTrajectory(joint_names=("hinge",), t=np.array([0.0, 0.2]), positions=np.array([[0.0], [0.1]]))
    sequence = JointCommandSequence(joint_names=("hinge",), name="path",
                                    steps=(Command((JointCommand(joint="hinge", mode="follow", trajectory=path),)),
                                           Condition((FollowEnded(1e9),))))
    backend = Loopback()
    run = run_sequence(HardwareInterface(TABLE, backend=backend), sequence)
    assert run.status == "done"
    assert all(sent.stiffness is None or math.isnan(float(sent.stiffness[0])) for sent in backend.written)


def test_max_seconds_ends_a_run_that_would_not_end():
    hold = JointCommandSequence(joint_names=("hinge",), name="hold forever",
                                steps=(Command((JointCommand(joint="hinge", mode="hold", max_effort=1.0),)),
                                       Condition((FollowEnded(1e-9),), timeout=1e6)))
    run = run_sequence(HardwareInterface(TABLE, backend=Loopback()), hold, max_seconds=0.5)
    assert run.status == "timeout"
    assert 0.5 <= run.states[-1].header.stamp <= 0.52


# ---------------------------------------------------------------------------------------------------- pacing (2026-11-28)
# WHY: on the real CAN 11 pendulum a read returns in ~1-2 ms, but the controller advances its clock by hw.period_s (10 ms) per tick,
# so an unpaced loop ran every planned move ~5x fast and every Settled dwell ~5x short. A real (or wall-clock) backend is paced to
# hw.period_s; a simulated one is not (its clock is the tick), so sim stays as fast as the CPU.


class FakeClock:
    """A monotonic clock that only sleep() and the backend's read cost advance."""

    def __init__(self) -> None:
        self.now, self.sleeps = 100.0, []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class RealLoopback(Loopback):
    simulated = False

    def __init__(self, clock: FakeClock, read_cost_s: float = 0.0015) -> None:
        super().__init__()
        self.clock, self.read_cost_s, self.read_at = clock, read_cost_s, []

    def read(self) -> ServoState:
        self.read_at.append(self.clock.now)
        self.clock.now += self.read_cost_s
        return super().read()


def _hold_sequence(seconds: float) -> JointCommandSequence:
    from robot_msgs.control.helpers import hold, step, wait

    return JointCommandSequence(name="hold", steps=[step("hold", hold("hinge", 1.0), wait(seconds))])


def _hw(backend) -> HardwareInterface:
    return HardwareInterface(TABLE, backend=backend)


def test_a_real_backend_is_read_on_its_period_grid():
    clock = FakeClock()
    backend = RealLoopback(clock)
    run = run_sequence(_hw(backend), _hold_sequence(0.5), clock=clock, sleep=clock.sleep)
    assert run.status == "done"
    gaps = np.diff(backend.read_at)
    assert len(gaps) >= 40 and np.allclose(gaps, PERIOD, atol=1e-9), gaps[:5]  # every read 10 ms after the last, not 1.5 ms
    assert run.pace == {"paced": True, "period_s": PERIOD, "late": 0, "max_late_s": 0.0}


def test_a_stalled_real_read_re_anchors_and_never_bursts():
    clock = FakeClock()
    backend = RealLoopback(clock)
    stalled = {"done": False}
    original = backend.read

    def read():
        state = original()
        if len(backend.read_at) == 10 and not stalled["done"]:
            stalled["done"] = True
            clock.now += 0.05  # this read took 50 ms more (a USB hiccup)
        return state

    backend.read = read
    run = run_sequence(_hw(backend), _hold_sequence(0.3), clock=clock, sleep=clock.sleep)
    gaps = np.diff(backend.read_at)
    assert gaps.min() >= PERIOD - 1e-9  # no catch-up burst after the stall
    assert run.pace["late"] >= 1 and run.pace["max_late_s"] > 0.04


def test_a_simulated_backend_is_never_paced():
    clock = FakeClock()
    backend = Loopback()
    run = run_sequence(_hw(backend), _hold_sequence(0.5), clock=clock, sleep=clock.sleep)
    assert run.status == "done" and clock.sleeps == [] and run.pace["paced"] is False


def test_a_wall_clock_simulated_backend_is_paced_and_pace_overrides():
    clock = FakeClock()
    backend = Loopback()
    backend.wall_clock = True  # a twin that runs in real time (a remote core): the same grid as real
    run_sequence(_hw(backend), _hold_sequence(0.1), clock=clock, sleep=clock.sleep)
    assert clock.sleeps and all(s > 0 for s in clock.sleeps)
    clock2 = FakeClock()
    run = run_sequence(_hw(RealLoopback(clock2)), _hold_sequence(0.1), pace=False, clock=clock2, sleep=clock2.sleep)
    assert clock2.sleeps == [] and run.pace["paced"] is False
