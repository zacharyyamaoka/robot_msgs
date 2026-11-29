"""Device-free tests for a deployment's hold/brake policy and speed cap."""

import pytest

from robot_msgs.control import (
    Command, Condition, Elapsed, JointCommand, JointCommandController,
    JointCommandSequence, ServoState,
)
from robot_msgs.control.joint_command_controller import FaultPolicy


JOINTS = ("shoulder", "wrist")


def test_timeout_uses_per_joint_policy_and_latches_measured_hold():
    controller = JointCommandController(JOINTS, fault_policy=FaultPolicy(
        on_abort={"shoulder": "hold", "wrist": "brake"},
    ))
    goal = controller.submit(JointCommandSequence(steps=(
        Command((
            JointCommand.hold("shoulder", max_effort=8, feedforward_effort=2, stiffness=30),
            JointCommand.hold("wrist", max_effort=3),
        )),
        Condition(Elapsed(duration=1), timeout=0.01),
    )))
    controller.tick(ServoState(name=JOINTS, position=[0, 0], velocity=[0, 0]), 0.01)
    abort_tick = controller.tick(
        ServoState(name=JOINTS, position=[0.25, 0.4], velocity=[0, 0]), 0.01
    )
    held_tick = controller.tick(
        ServoState(name=JOINTS, position=[0.3, 0.4], velocity=[0, 0]), 0.01
    )
    assert controller.result(goal).status == "aborted"
    for tick in (abort_tick, held_tick):
        assert tick.modes == ("position", "brake")
        assert tick.command.position[0] == 0.25
        assert tick.command.max_effort[0] == 8
        assert tick.command.feedforward_effort[0] == 2
        assert tick.command.stiffness[0] == 30


def test_policy_caps_drive_setpoints_and_aborts_on_powered_overspeed():
    controller = JointCommandController(JOINTS, fault_policy=FaultPolicy(max_speed=0.4))
    goal = controller.submit(JointCommandSequence(
        steps=(
            Command((
                JointCommand.to("shoulder", 1.0, speed=2.0, max_effort=8),
                JointCommand.at_velocity("wrist", -2.0, max_effort=3),
            )),
            Condition(Elapsed(duration=1)),
        ),
        guard_policy="log",
    ))
    for _ in range(2):
        step = controller.tick(ServoState(name=JOINTS, position=[0, 0], velocity=[0, 0]), 0.01)
    assert tuple(step.command.position) == pytest.approx((0.004, -0.004))
    assert step.command.velocity[1] == -0.4

    controller.tick(ServoState(
        name=JOINTS, position=[0, 0], velocity=[0.41, 0.0], effort=[-2.0, 0.0]
    ), 0.01)
    assert controller.result(goal) is None
    controller.tick(ServoState(
        name=JOINTS, position=[0, 0], velocity=[0.41, 0.0], effort=[2.0, 0.0]
    ), 0.01)
    result = controller.result(goal)
    assert result.status == "aborted"
    assert "shoulder" in result.reason and "0.4 rad/s" in result.reason


def test_faulted_board_keeps_its_existing_stop_while_other_joints_obey_policy():
    controller = JointCommandController(JOINTS, fault_policy=FaultPolicy(
        on_abort={"shoulder": "brake", "wrist": "hold"},
    ))
    goal = controller.submit(JointCommandSequence(steps=(
        Command(tuple(JointCommand.hold(joint, max_effort=4) for joint in JOINTS)),
        Condition(Elapsed(duration=1)),
    )))
    state = ServoState(name=JOINTS, position=[0, 0], velocity=[0, 0])
    controller.tick(state, 0.01)
    outcome = controller.tick(state, 0.01, board_mode={"wrist": "fault"})
    assert controller.result(goal).status == "faulted"
    assert outcome.modes == ("brake", "stop")
