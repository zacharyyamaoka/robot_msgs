"""Device-free checks for sequence predicates on measured feedback."""

import math

import pytest

from robot_msgs.control import (
    Command, Condition, Elapsed, FailWhen, FollowEnded, InCollision,
    JointCommand, JointCommandController, JointCommandSequence, ServoState,
)
from robot_msgs.control.primitives import Above, Below, Drift, Ringing, TrackingError
from robot_msgs.trajectory import JointTrajectory


JOINTS = ("shoulder", "wrist")


def tick(controller, positions, **channels):
    return controller.tick(
        ServoState(name=JOINTS, position=positions, velocity=[0.0, 0.0], **channels),
        0.01,
    )


def start(controller, *steps):
    return controller.submit(JointCommandSequence(joint_names=JOINTS, steps=steps))


def test_drift_is_relative_to_each_condition_start_and_works_in_fail_when():
    controller = JointCommandController(JOINTS)
    drift = Drift("wrist", 0.25)
    goal = start(
        controller,
        Condition(drift),
        Condition(Elapsed(duration=1), fail=(FailWhen(drift, "wrist slipped"),)),
    )
    for wrist in (2.0, 2.25, 2.5, 2.26):
        tick(controller, [0.0, wrist])
        assert controller.result(goal) is None
    tick(controller, [0.0, 2.24])
    assert controller.result(goal).reason == "wrist slipped"
    assert Condition.from_dict(Condition(drift).to_dict()).until == (drift,)


@pytest.mark.parametrize(
    ("predicate", "channel", "clean", "fault"),
    [
        (Above("wrist", "temperature", 60), "temperature", 60, 61),
        (Below("wrist", "voltage", 20), "voltage", 20, 19),
        (Above("wrist", "effort", 2), "effort", -3, 3),
    ],
)
def test_comparisons_use_measured_channel_and_ignore_missing_samples(
    predicate, channel, clean, fault
):
    controller = JointCommandController(JOINTS)
    goal = start(
        controller,
        Condition(Elapsed(duration=1), fail=(FailWhen(predicate, channel),)),
    )
    tick(controller, [0, 0])
    tick(controller, [0, 0], **{channel: [fault, math.nan]})
    tick(controller, [0, 0], **{channel: [fault, clean]})
    assert controller.result(goal) is None
    tick(controller, [0, 0], **{channel: [clean, fault]})
    assert controller.result(goal).reason == channel


def test_ringing_needs_full_cycles_above_amplitude_inside_the_window():
    controller = JointCommandController(JOINTS)
    goal = start(
        controller,
        Command((JointCommand.hold("shoulder", max_effort=10),)),
        Condition(Elapsed(duration=1), fail=(
            FailWhen(Ringing("shoulder", 0.1, 2, 0.055), "shoulder ringing"),
        )),
    )
    clean = [0.0, 0.05, -0.05, 0.2, -0.2, 0.2] + [0.0] * 7 + [-0.2, 0.2, -0.2, 0.2]
    for position in clean:
        tick(controller, [position, 0.0])
        assert controller.result(goal) is None
    tick(controller, [-0.2, 0.0])
    assert controller.result(goal).reason == "shoulder ringing"


@pytest.mark.parametrize("via", [None, "jtc"])
def test_tracking_error_dwell_is_continuous_per_joint_and_names_the_trip(via):
    controller = JointCommandController(JOINTS)
    trajectory = JointTrajectory(
        joint_names=JOINTS, t=[0.0, 1.0], positions=[[0.0, 0.0], [1.0, 1.0]]
    )
    goal = start(
        controller,
        Command(tuple(JointCommand.follow(joint, trajectory, via=via) for joint in JOINTS)),
        Condition(FollowEnded(), fail=(
            FailWhen(TrackingError(JOINTS, 0.1, 0.02), "tracking fault"),
        )),
    )

    errors = [(0, 0), (0.2, 0), (0.2, 0), (0, -0.2), (0, -0.2), (0.2, 0),
              (0.2, 0), (0.2, 0)]
    for sample, (shoulder, wrist) in enumerate(errors):
        target = 0.01 * sample
        tick(controller, [target + shoulder, target + wrist])
        if sample < len(errors) - 1:
            assert controller.result(goal) is None
    result = controller.result(goal)
    assert result.status == "aborted"
    assert result.reason == "tracking fault (shoulder)"


def test_collision_fail_guard_uses_detector_even_on_first_tick():
    class Detector:
        def contact(self, state, command, t):
            return {"wrist": True}

    controller = JointCommandController(JOINTS, detector=Detector())
    goal = start(
        controller,
        Command((JointCommand.hold("wrist", max_effort=4),)),
        Condition(Elapsed(duration=1), fail=(FailWhen(InCollision("wrist"), "wrist contact"),)),
    )
    tick(controller, [0, 0])
    assert controller.result(goal).reason == "wrist contact"
