"""BTStatusChange / BTBlackboard (0.25.0): a behaviour tree's trace as typed messages, for a recorder (MCAP).

Prior art mirrored: BehaviorTree.CPP's StatusChangeLogger / FileLogger2 (timestamp, node uid, prev_status, status)
and ROS 2 nav2_msgs/BehaviorTreeStatusChange (timestamp, node_name, uid, previous_status, current_status).
"""

import json
import math

import pytest

from robot_msgs.behavior import BTBlackboard, BTStatusChange
from robot_msgs.std import Header


def change(**changes) -> BTStatusChange:
    base = dict(header=Header(stamp=1.5), tree_id="Bringup", step=0, tick=3, node="Home",
                path="Bringup/Sequence/Home", kind="action", status="SUCCESS", previous_status="RUNNING")
    return BTStatusChange(**{**base, **changes})


def test_a_status_change_is_one_transition_of_one_node_on_the_trees_clock():
    row = change()
    assert row.type_name == "behavior/BTStatusChange"
    assert (row.header.stamp, row.tick, row.path, row.status, row.previous_status) == (
        1.5, 3, "Bringup/Sequence/Home", "SUCCESS", "RUNNING")
    assert BTStatusChange.from_dict(json.loads(json.dumps(row.to_dict()))) == row


def test_the_previous_status_may_be_unknown_but_a_status_is_always_one_of_bt_cpps():
    assert change(previous_status="").previous_status == ""
    with pytest.raises(ValueError, match="status"):
        change(status="DONE")
    with pytest.raises(ValueError, match="previous_status"):
        change(previous_status="done")
    with pytest.raises(ValueError, match="tick"):
        change(tick=-1)
    with pytest.raises(ValueError, match="step"):
        change(step=1.5)


def test_a_blackboard_is_json_text_per_key_and_reads_back_as_values():
    board = BTBlackboard.of({"homed": True, "bins": ["paper", "plastic"], "speed": 0.5, "tool": None},
                            tree_id="Bringup", tick=4, header=Header(stamp=2.0))
    assert board.type_name == "behavior/BTBlackboard"
    assert board.entries["bins"] == '["paper", "plastic"]'
    assert board.values() == {"homed": True, "bins": ["paper", "plastic"], "speed": 0.5, "tool": None}
    assert list(board.entries) == ["bins", "homed", "speed", "tool"], "keys sorted, so equal boards are equal text"
    assert BTBlackboard.from_dict(json.loads(json.dumps(board.to_dict()))) == board


def test_a_blackboard_entry_must_be_json_text():
    with pytest.raises(ValueError, match="JSON"):
        BTBlackboard(entries={"a": "not json"})
    assert math.isnan(BTBlackboard.of({"a": math.nan}).values()["a"]), "NaN as Python's json writes it, like a trace"


def test_blackboard_of_takes_a_json_default_for_values_json_cannot_spell():
    class Pose:
        def __init__(self):
            self.x = 1.0

    with pytest.raises(TypeError):
        BTBlackboard.of({"pose": Pose()})
    assert BTBlackboard.of({"pose": Pose()}, default=vars).values() == {"pose": {"x": 1.0}}


def test_both_have_a_wire_layout_so_a_recorder_can_write_them():
    """WHY: they exist to reach like_keras's MCAP backend; BTState's free JSON blackboard has no layout there."""
    import dataclasses
    import typing

    from test_wire_layout_types import _carried

    for cls in (BTStatusChange, BTBlackboard):
        hints = typing.get_type_hints(cls)
        assert all(_carried(hints[f.name]) for f in dataclasses.fields(cls)), cls
