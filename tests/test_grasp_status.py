"""GraspStatus and GraspExpectation: a grasp monitor's belief and its prior. Tests first."""

import math

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs.manipulation import GRASP_FAILURES, GRASP_STATES, GraspExpectation, GraspStatus
from robot_msgs.std import Header


def held(**changes):
    fields = dict(
        state="held",
        held=True,
        confidence=0.97,
        gap_fraction=0.21,
        reason="holding (jaw held 0.210 of the span short of its target)",
        previous_state="closing",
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
    assert GRASP_STATES == (
        "open",
        "closing",
        "held",
        "empty",
        "lost",
        "too_wide",
        "too_narrow",
        "fault",
    )
    assert GRASP_FAILURES == ("empty", "lost", "too_wide", "too_narrow", "fault")


def test_double_is_gone_too_wide_replaces_it():
    with pytest.raises(ValueError, match="GraspStatus.state"):
        held(state="double")


@pytest.mark.parametrize(
    ("state", "held_value", "failed"),
    [
        ("open", False, False),
        ("closing", None, False),
        ("held", True, False),
        ("too_wide", False, True),
        ("too_narrow", False, True),
        ("empty", False, True),
        ("lost", False, True),
        ("fault", None, True),
    ],
)
def test_failed_follows_the_state(state, held_value, failed):
    status = GraspStatus(state=state, held=held_value, confidence=0.1, gap_fraction=0.0)
    assert status.failed is failed
    assert status.decided is (held_value is not None)


@pytest.mark.parametrize(
    ("state", "wrong_held"), [("closing", True), ("fault", False), ("held", None)]
)
def test_held_is_none_exactly_while_undecided(state, wrong_held):
    with pytest.raises(ValueError, match="GraspStatus.held"):
        GraspStatus(state=state, held=wrong_held, confidence=0.5, gap_fraction=0.0)


def test_held_is_the_consumers_threshold_so_a_borderline_held_state_may_read_false():
    # confidence is the belief; held = confidence >= the threshold; state is the category
    status = held(held=False, confidence=0.45)
    assert status.state == "held" and status.held is False


def test_previous_state_makes_edges_visible_without_memory():
    entered = GraspStatus(
        state="lost", held=False, confidence=0.01, gap_fraction=0.0, previous_state="held"
    )
    assert entered.changed and entered.entered_failure
    staying = entered.replace(previous_state="lost")
    assert not staying.changed and not staying.entered_failure
    first = GraspStatus(state="open", held=False, confidence=0.0, gap_fraction=0.9)
    assert first.previous_state == "" and first.changed


def test_an_unknown_previous_state_is_refused():
    with pytest.raises(ValueError, match="GraspStatus.previous_state"):
        held(previous_state="slipping")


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
    status = held(state="empty", held=False, gap_fraction=-0.007)
    assert status.gap_fraction == -0.007


def test_held_must_be_a_real_bool():
    with pytest.raises(ValueError, match="GraspStatus.held"):
        held(held=1)


# --- GraspExpectation --------------------------------------------------------------------------


def test_an_expectation_is_a_band_around_the_width():
    band = GraspExpectation(width_fraction=0.124, lower_fraction=0.109, upper_fraction=0.149)
    assert band.contains(0.124) and band.contains(0.109) and band.contains(0.149)
    assert not band.contains(0.163) and not band.contains(0.05)
    assert from_dict(to_dict(band)) == band


def test_from_width_takes_explicit_tolerances():
    # a chip bag squeezes far below its width; nothing about it may be wider than a hair
    bag = GraspExpectation.from_width(0.30, below=0.25, above=0.02, object_id="chip_bag")
    assert bag.lower_fraction == pytest.approx(0.05) and bag.upper_fraction == pytest.approx(0.32)
    assert bag.object_id == "chip_bag"


@pytest.mark.parametrize(
    ("lower", "width", "upper"),
    [(0.2, 0.1, 0.3), (0.0, 0.3, 0.2), (math.nan, 0.1, 0.2), (0.0, 0.1, 1.6)],
)
def test_an_expectation_is_ordered_and_finite(lower, width, upper):
    with pytest.raises(ValueError, match="GraspExpectation"):
        GraspExpectation(width_fraction=width, lower_fraction=lower, upper_fraction=upper)


def test_negative_tolerances_are_refused():
    with pytest.raises(ValueError, match="GraspExpectation"):
        GraspExpectation.from_width(0.1, below=-0.01, above=0.02)
