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
