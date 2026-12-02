"""GraspStatus: what a grasp monitor publishes every tick. Written before the type."""

import math

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs.manipulation import GRASP_STATES, GraspStatus
from robot_msgs.std import Header


def held(**changes):
    fields = dict(
        state="held",
        held=True,
        confidence=0.97,
        gap_fraction=0.21,
        reason="holding (jaw held 0.210 of the span short of its target)",
        header=Header(stamp=12.5),
    )
    fields.update(changes)
    return GraspStatus(**fields)


def test_a_held_status_round_trips_and_reads_its_stamp():
    status = held()
    assert status.held is True and status.decided and not status.failed
    assert status.stamp == 12.5
    assert from_dict(to_dict(status)) == status


def test_the_states_are_the_monitors_vocabulary():
    assert GRASP_STATES == ("open", "closing", "held", "empty", "lost", "double", "fault")


@pytest.mark.parametrize(
    ("state", "held_value", "failed"),
    [
        ("open", None, False),
        ("closing", None, False),
        ("held", True, False),
        ("double", True, True),
        ("empty", False, True),
        ("lost", False, True),
        ("fault", None, True),
    ],
)
def test_held_follows_the_state(state, held_value, failed):
    status = GraspStatus(state=state, held=held_value, confidence=0.9, gap_fraction=0.0)
    assert status.held is held_value
    assert status.failed is failed
    assert status.decided is (held_value is not None)


@pytest.mark.parametrize(
    ("state", "wrong_held"),
    [
        ("held", False),
        ("held", None),
        ("empty", True),
        ("lost", None),
        ("closing", True),
        ("fault", False),
    ],
)
def test_a_held_that_contradicts_the_state_is_refused(state, wrong_held):
    with pytest.raises(ValueError, match="GraspStatus.held"):
        GraspStatus(state=state, held=wrong_held, confidence=0.9, gap_fraction=0.0)


def test_an_unknown_state_is_refused():
    with pytest.raises(ValueError, match="GraspStatus.state"):
        held(state="slipping")


@pytest.mark.parametrize("confidence", [-0.01, 1.01, math.nan, math.inf])
def test_confidence_is_a_probability(confidence):
    with pytest.raises(ValueError, match="GraspStatus.confidence"):
        held(confidence=confidence)


@pytest.mark.parametrize("gap", [math.nan, math.inf, 1.6, -0.6])
def test_gap_fraction_is_a_finite_fraction_of_the_span(gap):
    with pytest.raises(ValueError, match="GraspStatus.gap_fraction"):
        held(gap_fraction=gap)


def test_a_slightly_negative_gap_is_kept_truthfully():
    # the jaw can read a hair past its target (homing repeats to ~0.01 of the span): never clipped
    assert held(state="empty", held=False, gap_fraction=-0.007).gap_fraction == -0.007


def test_held_must_be_a_real_bool():
    with pytest.raises(ValueError, match="GraspStatus.held"):
        held(held=1)
