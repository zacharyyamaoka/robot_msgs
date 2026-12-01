"""ConditionalJointTrajectory: a plain JointTrajectory plus triggers and branches as data, that
always flattens back to a plain JointTrajectory (pick loop v1, contract C6)."""

import json

import numpy as np
import pytest

import robot_msgs
from robot_msgs.std import Header
from robot_msgs.trajectory import (
    ConditionalJointTrajectory,
    JointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)

NAMES = ("shoulder", "elbow")
EMPTY_HAND = SignalCondition("gripper_width_m", "<", 0.004)


def ramp(start, rate, *, duration=1.0, dt=0.1, t0=0.0) -> JointTrajectory:
    """Straight-line joint motion from `start` at `rate` rad/s, sampled every `dt` from `t0`."""
    count = int(round(duration / dt)) + 1
    t = t0 + dt * np.arange(count)
    elapsed = (t - t0)[:, None]
    positions = np.asarray(start, float)[None, :] + elapsed * np.asarray(rate, float)[None, :]
    return JointTrajectory(t=t, joint_names=NAMES, positions=positions)


NOMINAL = ramp([0.0, 1.0], [1.0, -0.5], duration=2.0)  # bottom at 0.5 s: (0.5, 0.75)


def branch_from(owner: JointTrajectory, at_s: float, rate, *, duration=1.0, t0=0.0, **rest):
    """A ConditionalJointTrajectory that starts exactly at `owner`'s state at `at_s`."""
    start = owner.at(owner.t[0] + at_s).positions
    return ConditionalJointTrajectory(
        trajectory=ramp(start, rate, duration=duration, t0=t0), **rest
    )


def pick_message() -> ConditionalJointTrajectory:
    # regrasp@bottom's own plan has a nested ready@top decision 0.3 s into it.
    regrasp_path = branch_from(NOMINAL, 0.5, [-1.0, 0.2], duration=1.0, t0=7.0)
    nested_ready = TrajectoryBranch(
        "ready@top",
        0.3,
        EMPTY_HAND,
        branch_from(regrasp_path.trajectory, 0.3, [0.0, 0.0], duration=0.4),
    )
    regrasp = regrasp_path.replace(
        branches=(nested_ready,), triggers=(TrajectoryTrigger(0.6, "clear_view"),)
    )
    return ConditionalJointTrajectory(
        trajectory=NOMINAL,
        triggers=(TrajectoryTrigger(1.5, "release", {"slot": "bin_a"}),),
        branches=(
            TrajectoryBranch("regrasp@bottom", 0.5, EMPTY_HAND, regrasp),
            TrajectoryBranch(
                "regrasp@top", 1.0, EMPTY_HAND, branch_from(NOMINAL, 1.0, [0.3, 0.3], duration=0.5)
            ),
        ),
    )


# ── the plain trajectory comes back unchanged ───────────────────────────────


def test_nominal_is_the_wrapped_trajectory_unchanged():
    message = pick_message()
    assert message.nominal() is NOMINAL


def test_flatten_with_nothing_taken_is_the_nominal():
    message = pick_message()
    assert message.flatten() == NOMINAL
    assert message.flatten([]) == message.nominal()


def test_plain_wraps_a_trajectory_with_no_triggers_or_branches():
    message = ConditionalJointTrajectory.plain(NOMINAL)
    assert message.trajectory is NOMINAL
    assert message.triggers == () and message.branches == ()
    assert message.flatten() == NOMINAL and message.branch_names() == ()


# ── flatten: one branch outcome as a plain trajectory ───────────────────────


def test_flatten_one_branch_is_nominal_up_to_at_s_then_the_branch():
    message = pick_message()
    flat = message.flatten(["regrasp@bottom"])
    regrasp = message.branches[0].then.trajectory
    assert isinstance(flat, JointTrajectory)
    assert flat.joint_names == NAMES
    assert np.all(np.diff(flat.t) > 0.0)  # strictly increasing on one clock
    head = flat.window(0.0, 0.5 - 1e-9)
    np.testing.assert_array_equal(head.positions, NOMINAL.window(0.0, 0.5 - 1e-9).positions)
    # the branch's t = 0 (its t[0] = 7.0) maps to the owner's 0.5 s: offset 0.5 - 7.0
    tail = flat.window(0.5, flat.end_time)
    np.testing.assert_allclose(tail.t, regrasp.t - 7.0 + 0.5, atol=1e-12)
    np.testing.assert_array_equal(tail.positions, regrasp.positions)
    assert flat.end_time == pytest.approx(0.5 + regrasp.duration)
    # positions are continuous at the switch: one sample step, never a jump
    steps = np.abs(np.diff(flat.positions, axis=0)).max(axis=1)
    assert steps.max() <= 0.1 + 1e-12


def test_flatten_a_nested_branch_chains_both_switches_on_one_clock():
    message = pick_message()
    flat = message.flatten(["regrasp@bottom", "ready@top"])
    ready = message.branches[0].then.branches[0].then.trajectory
    # nominal to 0.5, regrasp to 0.5 + 0.3, then ready to its end
    assert flat.end_time == pytest.approx(0.8 + ready.duration)
    np.testing.assert_allclose(flat.at(0.8).positions, ready.positions[0], atol=1e-12)
    np.testing.assert_allclose(flat.positions[-1], ready.positions[-1], atol=1e-12)
    assert np.all(np.diff(flat.t) > 0.0)
    # the nested name alone is never reached: its owner was not taken
    assert message.flatten(["ready@top"]) == NOMINAL


def test_flatten_takes_the_first_decision_reached_as_the_controller_does():
    """`taken` is the set of guards that hold; the earliest decision point switches and the owner's
    later branches are never evaluated, exactly as the branching JTC runs them."""
    message = pick_message()
    both = message.flatten(["regrasp@bottom", "regrasp@top"])
    assert both == message.flatten(["regrasp@bottom"])
    top = message.flatten(["regrasp@top"])
    assert top.end_time == pytest.approx(1.0 + 0.5)


def test_flatten_refuses_an_unknown_branch_name():
    with pytest.raises(ValueError, match="regrasp@side"):
        pick_message().flatten(["regrasp@side"])


def test_flatten_takes_a_single_name_as_one_name_not_its_letters():
    message = pick_message()
    assert message.flatten("regrasp@top") == message.flatten(["regrasp@top"])


def test_flatten_keeps_header_frame_and_static_fields_of_the_nominal():
    header = Header(stamp=3.0, frame_id="base_link")
    nominal = NOMINAL.replace(header=header)
    branch = branch_from(nominal, 0.5, [0.0, 0.0])
    branch = branch.replace(trajectory=branch.trajectory.replace(header=Header(stamp=99.0)))
    message = ConditionalJointTrajectory(
        trajectory=nominal, branches=(TrajectoryBranch("stop", 0.5, EMPTY_HAND, branch),)
    )
    flat = message.flatten(["stop"])
    assert flat.header == header  # the branch's own stamp does not move it: at_s does
    assert flat.end_time == pytest.approx(1.5)


def test_branch_names_are_every_name_depth_first():
    assert pick_message().branch_names() == ("regrasp@bottom", "ready@top", "regrasp@top")


# ── validate ────────────────────────────────────────────────────────────────


def test_validate_accepts_branches_that_start_at_the_owner_state():
    message = pick_message()
    assert message.validate() is message


def test_validate_catches_a_branch_that_starts_off_the_owner_state():
    off = ConditionalJointTrajectory(trajectory=ramp([0.5, 0.80], [0.0, 0.0]))  # elbow 0.05 rad off
    message = ConditionalJointTrajectory(
        trajectory=NOMINAL, branches=(TrajectoryBranch("regrasp@bottom", 0.5, EMPTY_HAND, off),)
    )
    with pytest.raises(ValueError, match=r"regrasp@bottom.*elbow"):
        message.validate()
    message.validate(tol_rad=0.1)  # within a looser tolerance


def test_validate_catches_a_nested_branch_off_its_owner():
    message = pick_message()
    regrasp = message.branches[0].then
    nested = regrasp.branches[0]
    bad = nested.then.replace(trajectory=nested.then.trajectory.replace(
        positions=nested.then.trajectory.positions + 0.01))  # fmt: skip
    broken = message.replace(
        branches=(
            message.branches[0].replace(then=regrasp.replace(branches=(nested.replace(then=bad),))),
            message.branches[1],
        )
    )
    with pytest.raises(ValueError, match="ready@top"):
        broken.validate()


def test_validate_catches_a_decision_or_trigger_past_the_end():
    late = ConditionalJointTrajectory(
        trajectory=NOMINAL,
        branches=(
            TrajectoryBranch("late", 2.5, EMPTY_HAND, branch_from(NOMINAL, 2.0, [0.0, 0.0])),
        ),
    )
    with pytest.raises(ValueError, match="late"):
        late.validate()
    with pytest.raises(ValueError, match="after_end"):
        ConditionalJointTrajectory(
            trajectory=NOMINAL, triggers=(TrajectoryTrigger(2.5, "after_end"),)
        ).validate()


def test_validate_catches_a_branch_on_other_joints():
    other = ConditionalJointTrajectory(
        trajectory=JointTrajectory(t=[0.0, 1.0], joint_names=("a", "b"), positions=np.zeros((2, 2)))
    )
    message = ConditionalJointTrajectory(
        trajectory=NOMINAL, branches=(TrajectoryBranch("x", 0.0, EMPTY_HAND, other),)
    )
    with pytest.raises(ValueError, match="joints"):
        message.validate()


def test_at_s_must_be_finite_and_not_negative():
    with pytest.raises(ValueError, match="at_s"):
        TrajectoryTrigger(-0.1, "early")
    with pytest.raises(ValueError, match="at_s"):
        TrajectoryBranch("x", float("nan"), EMPTY_HAND, ConditionalJointTrajectory.plain(NOMINAL))


# ── SignalCondition: a guard as data ────────────────────────────────────────


@pytest.mark.parametrize(
    ("op", "below", "equal", "above"),
    [("<", True, False, False), ("<=", True, True, False),
     (">", False, False, True), (">=", False, True, True)],
)  # fmt: skip
def test_signal_condition_holds_for_every_op(op, below, equal, above):
    condition = SignalCondition("gripper_width_m", op, 0.004)
    assert condition.holds({"gripper_width_m": 0.001}) is below
    assert condition.holds({"gripper_width_m": 0.004}) is equal
    assert condition.holds({"gripper_width_m": 0.010}) is above


def test_signal_condition_is_false_when_the_signal_is_missing_or_nan():
    assert EMPTY_HAND.holds({}) is False
    assert EMPTY_HAND.holds({"other": 0.0}) is False
    assert SignalCondition("w", ">=", 0.0).holds({"w": float("nan")}) is False


def test_signal_condition_refuses_an_unknown_op():
    with pytest.raises(ValueError, match="op"):
        SignalCondition("gripper_width_m", "==", 0.0)


# ── it is a message: frozen, equal by value, serialisable ───────────────────


def test_round_trips_through_json_and_npz(tmp_path):
    message = pick_message()
    again = robot_msgs.from_dict(json.loads(json.dumps(message.to_dict())))
    assert again == message
    assert again.flatten(["regrasp@bottom", "ready@top"]) == message.flatten(
        ["regrasp@bottom", "ready@top"]
    )
    assert again.triggers[0].payload == {"slot": "bin_a"}
    path = message.save(tmp_path / "plan.npz")
    assert ConditionalJointTrajectory.load(path) == message


def test_types_are_registered_messages():
    types = robot_msgs.message_types()
    for cls in (ConditionalJointTrajectory, TrajectoryBranch, TrajectoryTrigger, SignalCondition):
        assert types[cls.type_name] is cls
    assert ConditionalJointTrajectory.type_name == "trajectory/ConditionalJointTrajectory"


def test_exported_from_the_package_root_domain():
    from robot_msgs import trajectory

    assert trajectory.ConditionalJointTrajectory is ConditionalJointTrajectory
    assert "ConditionalJointTrajectory" in trajectory.__all__
