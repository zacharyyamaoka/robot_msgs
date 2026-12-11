"""JointCommand mode "current": a q-axis current (A) for a servo model's inner seam (robot_models PEP 0015).

Frozen before the build. The mode is what a firmware twin pushes into its physics model; no controller drives it,
so both JointCommandControllers reject a sequence that carries one, with the reason in the result.
"""

from __future__ import annotations

import math

import pytest

from robot_msgs.control import (
    Command,
    JointCommand,
    JointCommandController,
    JointCommandSequence,
)
from robot_msgs.control.joint_command import MODES


def test_current_is_a_mode_and_its_classmethod_carries_q_and_optional_d_axis_current():
    assert "current" in MODES
    command = JointCommand.current("j1", 1.5)
    assert (command.joint, command.mode, command.q_axis_current, command.d_axis_current) == ("j1", "current", 1.5, None)
    both = JointCommand.current("j1", -2.0, d_axis_current=-0.25)
    assert (both.q_axis_current, both.d_axis_current) == (-2.0, -0.25)
    assert JointCommand.current("j1", 0.0).q_axis_current == 0.0


def test_current_is_stored_as_float():
    command = JointCommand.current("j1", 2)
    assert type(command.q_axis_current) is float
    assert type(JointCommand.current("j1", 1, d_axis_current=1).d_axis_current) is float


def test_current_round_trips_through_dict():
    command = JointCommand.current("j1", 0.75, d_axis_current=0.1)
    assert JointCommand.from_dict(command.to_dict()) == command
    assert command.to_dict()["q_axis_current"] == 0.75


@pytest.mark.parametrize("value", [None, math.nan, math.inf, -math.inf])
def test_current_needs_a_finite_q_axis_current(value):
    with pytest.raises(ValueError, match="q_axis_current"):
        JointCommand(joint="j1", mode="current", q_axis_current=value)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_current_d_axis_current_must_be_finite(value):
    with pytest.raises(ValueError, match="d_axis_current"):
        JointCommand.current("j1", 1.0, d_axis_current=value)


@pytest.mark.parametrize("mode_kwargs", [
    {"mode": "effort", "feedforward_effort": 0.1},
    {"mode": "limp"},
    {"mode": "heat", "d_axis_current": 0.3},
    {"mode": "position", "position": 0.0, "speed": 1.0, "max_effort": 1.0},
])
def test_q_axis_current_on_any_other_mode_is_refused(mode_kwargs):
    with pytest.raises(ValueError, match="q_axis_current"):
        JointCommand(joint="j1", q_axis_current=1.0, **mode_kwargs)


@pytest.mark.parametrize("extra", [{"feedforward_effort": 0.2}, {"max_effort": 1.0}])
def test_current_takes_no_effort_fields(extra):
    with pytest.raises(ValueError):
        JointCommand(joint="j1", mode="current", q_axis_current=1.0, **extra)


def test_current_cannot_name_every_joint():
    with pytest.raises(ValueError):
        JointCommand.current("*", 1.0)


def test_heat_still_validates_its_d_axis_current_as_before():
    assert JointCommand.heat("j1", 0.35).d_axis_current == 0.35
    with pytest.raises(ValueError, match="d_axis_current"):
        JointCommand.heat("j1", -0.35)
    with pytest.raises(ValueError, match="d_axis_current"):
        JointCommand(joint="j1", mode="effort", feedforward_effort=0.1, d_axis_current=0.2)


def _sequence_with_current():
    return JointCommandSequence(joint_names=("j1",), steps=(Command((JointCommand.current("j1", 1.0),)),))


def test_the_python_controller_rejects_a_current_command_with_the_reason():
    controller = JointCommandController(("j1",))
    goal = controller.submit(_sequence_with_current())
    result = controller.result(goal)
    assert result.status == "rejected"
    assert "current" in result.reason and "servo model" in result.reason


def test_the_cpp_controller_rejects_a_current_command_with_the_same_reason():
    from robot_msgs.control.joint_command_controller_cpp import JointCommandControllerCpp, cpp_available

    reason = cpp_available(("j1",))
    if reason:
        pytest.skip(reason)
    python = JointCommandController(("j1",))
    cpp = JointCommandControllerCpp(("j1",))
    expected = python.result(python.submit(_sequence_with_current()))
    actual = cpp.result(cpp.submit(_sequence_with_current()))
    assert actual.status == "rejected"
    assert actual.reason == expected.reason


def test_a_recording_from_before_0_36_without_q_axis_current_still_decodes():
    old = JointCommand.effort("j1", 0.5).to_dict()
    del old["q_axis_current"]
    assert JointCommand.from_dict(old) == JointCommand.effort("j1", 0.5)
