"""ComponentStatus (0.40): where a component is in its three-level state machine, as one message.

Zach, Daily Note 2026-12-12: "Lifecycle outer / mode/readiness / Activity ... activity levels are within each mode ...
for now I think we can emit via a single port".
"""

import pytest

from robot_msgs.std import ComponentStatus, Header
from robot_msgs.std.component_status import ACTIVITIES, LIFECYCLES
from robot_msgs.std.diagnostic_record import MODES


def test_the_zero_value_is_starting_up_and_idle():
    status = ComponentStatus(header=Header(1.0), path="cell.arm.j1")
    assert (status.lifecycle, status.mode, status.leaf, status.activity) == ("unconfigured", "initialization", "", "idle")


def test_where_names_the_whole_path_outer_to_inner():
    status = ComponentStatus(header=Header(1.0), path="cell.arm.j1", lifecycle="active", mode="operational",
                             leaf="ready", activity="running", code="homing.j2", message="homing J2, 3 of 5")
    assert status.where == "active / operational.ready / running homing.j2"


def test_the_fixed_headers_are_the_standard_vocabularies():
    assert LIFECYCLES == ("unconfigured", "inactive", "active", "finalized", "error_processing")  # like_keras A88, ROS 2
    assert ACTIVITIES == ("idle", "running", "succeeded", "failed")  # BehaviorTree.CPP NodeStatus, lower case
    assert "operational" in MODES


@pytest.mark.parametrize("field, bad", [("lifecycle", "running"), ("mode", "ok"), ("activity", "SUCCESS"),
                                        ("code", "Homing J2"), ("leaf", "maintenance.faulted")])
def test_values_outside_the_vocabulary_are_refused(field, bad):
    with pytest.raises(ValueError):
        ComponentStatus(header=Header(1.0), path="j1", **{field: bad})


def test_activity_only_lives_inside_operational():
    """Zach: "activity levels are within each mode". A part that is not operational is doing nothing it was asked to."""
    with pytest.raises(ValueError, match="operational"):
        ComponentStatus(header=Header(1.0), path="j1", mode="maintenance", activity="running")
    # a finished activity may stay visible after the part leaves operational (the failure that put it there)
    ComponentStatus(header=Header(1.0), path="j1", mode="maintenance", activity="failed", code="homing.j2")


def test_key_values_ride_in_header_meta():
    status = ComponentStatus(header=Header(1.0, meta={"joint": "j2", "step": "3"}), path="j1", lifecycle="active",
                             mode="operational", leaf="ready", activity="running", code="homing.j2")
    assert status.values == {"joint": "j2", "step": "3"}


def test_round_trips_like_every_message():
    from robot_msgs import from_dict, to_dict  # noqa: PLC0415

    status = ComponentStatus(header=Header(1.0), path="j1", lifecycle="inactive", mode="maintenance", leaf="inactive")
    assert from_dict(to_dict(status)) == status


def test_the_levels_are_enums_that_are_their_words():
    """Zach, 2026-12-12: "isntead of using like a string for "running" I feel you should be using an enum?"."""
    from robot_msgs.std import Activity, Lifecycle, Mode

    status = ComponentStatus(header=Header(1.0), path="j1", lifecycle=Lifecycle.ACTIVE, mode=Mode.OPERATIONAL,
                             leaf="ready", activity=Activity.RUNNING, code="homing.j2")
    assert status.activity == Activity.RUNNING == "running", "a member is its word: old readers are unchanged"
    assert type(status.activity) is str and type(status.mode) is str, "the message stores the plain word"
    assert status.where == "active / operational.ready / running homing.j2"
    assert tuple(Activity) == ACTIVITIES and tuple(Lifecycle) == LIFECYCLES and tuple(Mode) == MODES
