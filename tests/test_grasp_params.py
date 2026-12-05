"""GraspParams / GraspTolerance (2026-12-05): the item's width, the interim open rule, the held range."""

import json

import pytest

from robot_msgs.trajectory import OPEN_MARGIN_M, GraspParams, GraspTolerance, HandParams


def test_the_interim_open_rule_is_the_item_plus_15_mm():
    assert OPEN_MARGIN_M == 0.015
    assert GraspParams(object_width=0.025).open_width == pytest.approx(0.040)
    assert GraspParams(object_width=0.025, grasp_width=0.05).open_width == 0.05
    item = GraspParams.for_item(0.025)
    assert item.grasp_width == pytest.approx(0.040)
    assert item.tol.holds(0.020) and not item.tol.holds(0.003) and not item.tol.holds(0.045)


def test_grasp_width_never_narrower_than_the_item_and_close_never_wider():
    with pytest.raises(ValueError, match="narrower"):
        GraspParams(object_width=0.03, grasp_width=0.02)
    with pytest.raises(ValueError, match="wider"):
        GraspParams(object_width=0.03, close_width=0.04)
    with pytest.raises(ValueError):
        GraspParams(object_width=-0.01)
    with pytest.raises(ValueError):
        GraspParams(object_width=0.03, max_effort=0.0)


def test_tolerance_range_is_ordered_and_open_ended():
    with pytest.raises(ValueError, match="below"):
        GraspTolerance(min_closed_width=0.02, max_closed_width=0.01)
    assert GraspTolerance(min_closed_width=0.005).holds(1.0)
    assert not GraspTolerance(min_closed_width=0.005).holds(0.004)


def test_hand_params_carry_a_grasp_and_round_trip():
    hand = HandParams(width=0.04, grasp=GraspParams.for_item(0.025, max_effort=20.0, object_id="7.1/0"))
    back = HandParams.from_dict(json.loads(json.dumps(hand.to_dict())))
    assert back.grasp.object_width == 0.025 and back.grasp.tol.max_closed_width == pytest.approx(0.04)
    assert back.grasp.object_id == "7.1/0"
    with pytest.raises(TypeError):
        HandParams(grasp={"object_width": 0.02})
