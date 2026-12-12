"""ActivityStatus (0.43): what a component is doing, on its own port, for machines.

Zach, 2026-12-12: "Who reads the mode and lifecycle? I feel that actually other machines reach that. wheres no other
machines should be reading the diagonsitics which are design for humans so for that reason I want to split thoose ...
ok lifecycle, mode, activity, dx each get their own port".
"""

import pytest

from robot_msgs.std import Activity, ActivityStatus, Header


def test_the_zero_value_is_idle():
    status = ActivityStatus(header=Header(1.0), path="cell.arm.j1")
    assert (status.activity, status.code, status.message) == ("idle", "", "")


def test_a_fixed_word_and_its_free_detail():
    status = ActivityStatus(header=Header(1.0, meta={"joint": "j2"}), path="j1", activity=Activity.RUNNING,
                            code="homing.j2", message="homing J2, 3 of 5")
    assert status.activity == Activity.RUNNING == "running" and type(status.activity) is str
    assert status.values == {"joint": "j2"}
    assert str(status.where) == "running homing.j2"


@pytest.mark.parametrize("field, bad", [("activity", "homing"), ("code", "Homing J2")])
def test_values_outside_the_vocabulary_are_refused(field, bad):
    with pytest.raises(ValueError):
        ActivityStatus(header=Header(1.0), path="j1", **{field: bad})


def test_round_trips_like_every_message():
    from robot_msgs import from_dict, to_dict  # noqa: PLC0415

    status = ActivityStatus(header=Header(1.0), path="j1", activity="failed", code="rezero", message="no index")
    assert from_dict(to_dict(status)) == status


def test_component_status_is_the_held_sum_of_the_three_ports_not_deprecated():
    """Zach 12-12: "internally we can hold a component status ... (so no need to depreciate)"."""
    from robot_msgs.std import ComponentStatus  # noqa: PLC0415

    assert "deprecated" not in ComponentStatus.__doc__.lower() and "holds" in ComponentStatus.__doc__.lower()
