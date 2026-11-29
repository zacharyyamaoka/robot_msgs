"""Static mixed-sequence gates. No runner or hardware is needed."""

from types import SimpleNamespace

from robot_msgs.control import (
    Capture, Command, Condition, Configure, Elapsed, HwCommandSequence, HwStep, JointCommand,
    JointCommandSequence, JointCommandStep, Settled, check, summarize,
)
from robot_msgs.trajectory import JointLimits, JointTrajectory, ServoCommandTrajectory


LIMITS = JointLimits(joint_names=("j",), min_position=[-0.5], max_position=[0.5],
                     max_effort=[1.5], max_velocity=[1.0])
SETTLED = Settled(joints=("j",), speed=0.01, dwell=0.02)


def arm_plan(*, position=0.3, until=(SETTLED,), mode="all"):
    return JointCommandSequence(steps=(
        Command((JointCommand.to("j", position, speed=0.5, max_effort=1.0),)),
        Condition(until, mode=mode),
    ))


def plan(arm):
    return HwCommandSequence({"arm": "joints", "camera": "camera"},
                             (HwStep("arm", arm), HwStep("camera", Capture("view"))), name="measure")


def test_description_limits_and_stable_summary():
    command = plan(arm_plan())
    assert check(command, SimpleNamespace(joint_limits=lambda: LIMITS)) == []
    assert str(summarize(command)) == str(summarize(command))
    assert all(word in str(summarize(command)) for word in ("arm", "camera", "view"))
    problems = check(plan(arm_plan(position=0.6)), LIMITS)
    assert any("limit" in reason and "j" in why and "0.6" in why for reason, why in problems)


def test_capture_requires_settle_on_each_completion_route():
    elapsed = Elapsed(duration=0.1)
    assert check(plan(arm_plan(until=(elapsed, SETTLED))), LIMITS) == []
    assert check(plan(arm_plan(until=(SETTLED,), mode="any")), LIMITS) == []
    for arm in (arm_plan(until=(elapsed,)), arm_plan(until=(elapsed, SETTLED), mode="any"),
                arm_plan(until=(Settled(joints=(), speed=0.01, dwell=0.02),))):
        assert any("settle" in reason for reason, _ in check(plan(arm), LIMITS))


def test_legacy_joint_step_passes_and_post_settle_command_refuses():
    old = JointCommandSequence(joint_names=("j",), steps=(JointCommandStep(
        name="go", commands=(JointCommand.to("j", 0.3, speed=0.5, max_effort=1.0),),
        done_when=(SETTLED,), timeout=1.0,
    ),))
    assert check(plan(old), LIMITS) == []
    tail = arm_plan().steps + (Command((JointCommand.to("j", 0.4, speed=0.5, max_effort=1.0),)),)
    assert any("settle" in reason for reason, _ in check(plan(arm_plan().replace(steps=tail)), LIMITS))


def test_address_kind_and_duplicate_findings():
    command = plan(arm_plan())
    invalid = command.replace(steps=command.steps + (HwStep("missing", Capture("view")),))
    reasons = [reason for reason, _ in check(invalid, LIMITS)]
    assert any("address" in reason for reason in reasons)
    assert any("tag" in reason for reason in reasons)
    wrong = command.replace(devices={"arm": "camera", "camera": "joints"})
    assert sum("kind" in reason for reason, _ in check(wrong, LIMITS)) == 2


def test_camera_only_exception_cannot_bypass_an_arm_declaration():
    steps = (HwStep("cam", Configure("exposure_us", 3000)), HwStep("cam", Capture("view")))
    assert check(HwCommandSequence({"cam": "camera"}, steps), LIMITS) == []
    with_arm = HwCommandSequence({"cam": "camera", "arm": "joints"}, steps)
    assert any("settle" in reason for reason, _ in check(with_arm, LIMITS))


def test_follow_checks_the_commanded_column_of_a_multijoint_trajectory():
    trajectory = JointTrajectory(joint_names=("j", "other"), t=[0.0, 1.0],
                                 positions=[[0.0, 2.0], [0.3, 2.0]])

    def follow(target):
        return JointCommandSequence(steps=(
            Command((JointCommand.follow("j", trajectory.replace(positions=target)),)),
            Condition(SETTLED),
        ))

    assert check(plan(follow(trajectory.positions)), LIMITS) == []
    problems = check(plan(follow([[0.0, 2.0], [0.8, 2.0]])), LIMITS)
    assert any(reason == "joint_limit" and "position" in why for reason, why in problems)


def test_follow_recognizes_the_servo_command_tape_and_checks_effort_caps():
    tape = ServoCommandTrajectory(
        joint_names=("j",), t=[0.0, 1.0], positions=[[0.0], [0.3]], max_effort=[[1.0], [1.4]],
    )

    def follow(recorded):
        return JointCommandSequence(steps=(
            Command((JointCommand.follow("j", recorded),)),
            Condition(SETTLED),
        ))

    assert check(plan(follow(tape)), LIMITS) == []
    excess = check(plan(follow(tape.replace(max_effort=[[1.0], [1.6]]))), LIMITS)
    assert any(reason == "joint_limit" and "effort" in why for reason, why in excess)
