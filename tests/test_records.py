"""Device-free acceptance for timestamped sequence evidence and the homing reducers."""

import json
import math

import pytest

from robot_msgs.control import (
    Command,
    Condition,
    Elapsed,
    JointCommand,
    JointCommandController,
    JointCommandSequence,
    Record,
    Reduce,
    ServoState,
)
from robot_msgs.std import Header


JOINTS = ("elbow", "wrist")


def test_round_trip_preserves_legacy_records_and_groups():
    single = Condition(Elapsed(duration=0.0), record=Record("elbow", "home"))
    legacy = single.to_dict()
    del legacy["record"]["channel"]
    decoded = Condition.from_dict(legacy)
    assert decoded.record == Record("elbow", "home", channel="position")
    assert isinstance(decoded.record, Record)

    group = single.replace(record=(single.record, Record("wrist", "home", channel="effort")))
    encoded = json.loads(json.dumps(group.to_dict()))
    assert Condition.from_dict(encoded).record == group.record
    with pytest.raises(ValueError, match="channel"):
        Record("elbow", "home", channel="voltage")


def test_group_records_and_curve_samples_use_state_stamps():
    controller = JointCommandController(JOINTS)
    condition = Condition(
        Elapsed(duration=0.02),
        sample=Record("elbow", "curve"),
        record=(
            Record("elbow", "touch"),
            Record("elbow", "touch", channel="effort"),
            Record("wrist", "touch", channel="velocity"),
        ),
    )
    goal = controller.submit(JointCommandSequence(joint_names=JOINTS, steps=(condition,)))
    for index, stamp in enumerate((52.75, 53.0, 54.0)):
        state = ServoState(
            name=JOINTS, position=(float(index), 4.0), velocity=(0.0, -0.25),
            effort=(7.5 + index, 0.0), header=Header(stamp=stamp),
        )
        controller.tick(state, 0.01)
    result = controller.result(goal)

    assert result.status == "done"
    assert result.records["curve"] == (
        (52.75, "elbow", "position", 0.0), (52.75, "elbow", "effort", 7.5),
        (53.0, "elbow", "position", 1.0), (53.0, "elbow", "effort", 8.5),
        (54.0, "elbow", "position", 2.0), (54.0, "elbow", "effort", 9.5),
    )
    assert result.records["touch"] == (
        (54.0, "elbow", "position", 2.0),
        (54.0, "elbow", "effort", 9.5),
        (54.0, "wrist", "velocity", -0.25),
    )


def test_frame_shift_only_changes_the_reducers_internal_position_touches():
    shared_tag = "touch:elbow:lower"
    touch = Condition(
        Elapsed(duration=0.0),
        record=(
            Record("elbow", shared_tag),
            Record("elbow", shared_tag, channel="effort"),
            Record("wrist", shared_tag),
        ),
    )
    controller = JointCommandController(JOINTS)
    goal = controller.submit(JointCommandSequence(joint_names=JOINTS, steps=(
        touch,
        Command((JointCommand.define("elbow", -0.5),)),
        Condition(Elapsed(duration=0.0), record=Record("elbow", "after_define")),
        Command((), reduce=Reduce("elbow", shared_tag)),
        Command((), reduce=Reduce("wrist", shared_tag)),
    )))
    controller.tick(ServoState(
        name=JOINTS, position=(1.5, 4.0), velocity=(0.0, 0.0),
        effort=(7.5, 0.0), header=Header(stamp=41.0),
    ), 0.01)
    result = controller.result(goal)

    assert result.status == "done"
    assert result.hardstops["elbow"].touches == (-0.5,)
    assert result.hardstops["wrist"].touches == (4.0,)
    assert result.records[shared_tag] == (
        (41.0, "elbow", "position", 1.5),
        (41.0, "elbow", "effort", 7.5),
        (41.0, "wrist", "position", 4.0),
    )
    assert result.records["after_define"] == ((41.0, "elbow", "position", 1.5),)


def test_missing_effort_is_unmeasured_and_timeout_keeps_samples():
    controller = JointCommandController(JOINTS)
    condition = Condition(
        Elapsed(duration=1.0), timeout=0.01,
        sample=Record("elbow", "curve"),
        record=Record("elbow", "done"),
    )
    goal = controller.submit(JointCommandSequence(joint_names=JOINTS, steps=(condition,)))
    for stamp in (2.0, 2.5):
        controller.tick(ServoState(
            name=JOINTS, position=(1.5, 4.0), velocity=(0.0, 0.0), header=Header(stamp=stamp),
        ), 0.01)
    result = controller.result(goal)

    assert result.status == "aborted"
    assert "done" not in result.records
    assert len(result.records["curve"]) == 4
    assert result.records["curve"][-1][:3] == (2.5, "elbow", "effort")
    assert math.isnan(result.records["curve"][-1][-1])
