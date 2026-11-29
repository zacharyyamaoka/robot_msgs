"""Device-free gain overrides on persistent joint drives."""

import math

import pytest

from robot_msgs.control import JointCommand, JointCommandController, JointCommandSequence, ServoState
from robot_msgs.control import helpers


@pytest.mark.parametrize(
    ("helper", "arguments"),
    [(helpers.hold, (2.0,)), (helpers.move_to, (0.1, 1.0, 2.0)), (helpers.move_by, (0.1, 1.0, 2.0))],
)
def test_gains_hold_until_the_same_joint_receives_a_new_command(helper, arguments):
    elbow = helper("elbow", *arguments, stiffness=12.5, damping=0.0)[0]
    wrist = helpers.hold("wrist", 2.0, damping=1.5)[0]
    reset_elbow = helpers.hold("elbow", 2.0)[0]
    sequence = JointCommandSequence(
        steps=(elbow, helpers.wait(0.02), wrist, helpers.wait(0.02), reset_elbow)
    )
    names = ("elbow", "wrist")
    controller = JointCommandController(names)
    goal = controller.submit(sequence)
    state = ServoState(name=names, position=[0.0, 0.0], velocity=[0.0, 0.0])
    ticks = [controller.tick(state, 0.01).command for _ in range(6)]

    for tick in ticks[:4]:
        assert tick.stiffness[0] == 12.5
        assert tick.damping[0] == 0.0
    assert math.isnan(ticks[0].damping[1])
    assert ticks[2].damping[1] == 1.5
    for tick in ticks[4:]:
        assert math.isnan(tick.stiffness[0])
        assert math.isnan(tick.damping[0])
        assert tick.damping[1] == 1.5
    assert controller.result(goal).status == "done"


def test_gain_overrides_round_trip_and_missing_fields_keep_the_defaults():
    command = JointCommand.hold("elbow", max_effort=2.0, stiffness=12.5, damping=0.0)
    fields = command.to_dict()
    restored = JointCommand.from_dict(fields)
    assert (restored.stiffness, restored.damping) == (12.5, 0.0)

    del fields["stiffness"]
    del fields["damping"]
    restored = JointCommand.from_dict(fields)
    assert (restored.stiffness, restored.damping) == (None, None)


@pytest.mark.parametrize("field", ["stiffness", "damping"])
@pytest.mark.parametrize("value", [-1.0, math.inf, math.nan])
def test_invalid_gains_are_rejected_at_plan_construction(field, value):
    with pytest.raises(ValueError, match=field):
        JointCommand.hold("elbow", max_effort=2.0, **{field: value})
