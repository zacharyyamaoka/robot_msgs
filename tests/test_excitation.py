"""Device-free acceptance for stock experiment drives and heat admission."""

import math
from types import SimpleNamespace

import pytest

from robot_msgs.control import BackendUnavailable, JointCommand, JointCommandController
from robot_msgs.control import JointCommandSequence, ServoCommand, ServoState, helpers, run_sequence
from robot_msgs.control.excitation import Excitation
from robot_msgs.control.primitives import Above, Command, Condition, Delay, Elapsed, FailWhen, RelaySwitches
from robot_msgs.std import Header


def sequence(*steps):
    return JointCommandSequence(joint_names=("j1",), steps=steps)


def sample(position=0.0, *, stamp=0.0, temperature=20.0):
    return ServoState(
        name=("j1",),
        position=[position],
        velocity=[0.0],
        effort=[0.0],
        temperature=[temperature],
        header=Header(stamp=stamp),
    )


@pytest.mark.parametrize("rate", [2.0, -2.0])
def test_effort_ramp_starts_at_zero_and_saturates_at_its_limit(rate):
    controller = JointCommandController(("j1",))
    controller.submit(sequence(*helpers.effort_ramp("j1", rate, 0.5), Delay(0.6)))
    commands = [controller.tick(sample(), 0.1).command for _ in range(5)]
    signed = math.copysign(1, rate)
    assert [command.feedforward_effort[0] for command in commands] == pytest.approx(
        [signed * value for value in (0.0, 0.2, 0.4, 0.5, 0.5)]
    )
    for command in commands:
        assert math.isnan(command.position[0])
        assert command.stiffness[0] == command.damping[0] == 0.0
        assert command.max_effort[0] == 0.5


@pytest.mark.parametrize("kind", ["chirp", "multisine"])
def test_excitation_is_bounded_round_trippable_and_uses_the_drive_clock(kind):
    waveform = Excitation(kind=kind, amplitude=0.7, band=(2.0, 8.0), duration=0.25)
    planned = sequence(Command((JointCommand.excite("j1", waveform),)), Delay(0.4))
    assert JointCommandSequence.from_dict(planned.to_dict()) == planned
    controller = JointCommandController(("j1",))
    controller.submit(planned)
    efforts = [controller.tick(sample(), 0.05).command.feedforward_effort[0] for _ in range(7)]
    assert efforts[0] == 0.0
    assert max(map(abs, efforts)) <= 0.7
    assert max(map(abs, efforts[1:5])) > 0.1
    assert efforts[5:] == [0.0, 0.0]
    if kind == "chirp":
        phase_cycles = 2.0 * 0.05 + 0.5 * (8.0 - 2.0) * 0.05**2 / 0.25
        assert efforts[1] == pytest.approx(0.7 * math.sin(math.tau * phase_cycles))
    else:
        expected = 0.7 * sum(math.sin(math.tau * hertz * 0.05) for hertz in (2, 5, 8)) / 3
        assert efforts[1] == pytest.approx(expected)


def test_relay_hysteresis_counts_wire_switches_then_hands_back_at_measured_position():
    planned = sequence(
        *helpers.relay("j1", (-0.8, 1.1), 0.05, switches=3, timeout=2.0),
    )
    assert JointCommandSequence.from_dict(planned.to_dict()) == planned
    controller = JointCommandController(("j1",))
    goal = controller.submit(planned)
    positions = (0.2, 0.23, 0.26, 0.21, 0.14, 0.26, 0.27)
    commands = [controller.tick(sample(position), 0.1).command for position in positions]
    assert [command.feedforward_effort[0] for command in commands] == [
        1.1, 1.1, -0.8, -0.8, 1.1, -0.8, 0.0
    ]
    assert commands[-1].position[0] == positions[-1]
    assert controller.result(goal).status == "done"


def test_relay_timeout_without_switches_holds_where_the_joint_is():
    controller = JointCommandController(("j1",))
    goal = controller.submit(sequence(
        Command((JointCommand.relay("j1", (-0.8, 1.1), 0.05),)),
        Condition((RelaySwitches("j1", 2),), timeout=0.2),
    ))
    commands = [controller.tick(sample(q), 0.1).command for q in (0.2, 0.21, 0.22)]
    assert commands[-1].position[0] == 0.22
    assert commands[-1].feedforward_effort[0] == 0.0
    result = controller.result(goal)
    assert result.status == "aborted" and "timeout" in result.reason


def test_relay_hands_back_before_subsequent_primitives_finish():
    controller = JointCommandController(("j1",))
    goal = controller.submit(sequence(
        *helpers.relay("j1", (-0.8, 1.1), 0.05, switches=1, timeout=2.0),
        Delay(0.5),
    ))
    commands = [controller.tick(sample(q), 0.1).command for q in (0.2, 0.26, 0.27, 0.28)]
    assert [command.feedforward_effort[0] for command in commands] == [1.1, -0.8, 0.0, 0.0]
    assert [command.position[0] for command in commands[2:]] == [0.27, 0.27]
    assert controller.result(goal) is None


class ThermalHardware:
    simulated = True
    period_s = 0.01
    joint_names = ("j1",)

    def __init__(self, *, supports_heat, hot=False):
        self.backend = SimpleNamespace(supports_heat=supports_heat)
        self.hot = hot
        self.reads = 0
        self.commands = []

    def read(self):
        state = sample(stamp=self.reads * self.period_s, temperature=80.0 if self.hot and self.reads else 20.0)
        self.reads += 1
        return state

    def write(self, command, defines):
        assert not defines
        self.commands.append(command)


def heating_sequence():
    return sequence(*helpers.heat(
        "j1", 0.35, duration=0.05, fail=(FailWhen(Above("j1", "temperature", 60.0), "hot motor"),)
    ))


def test_backend_without_explicit_heat_support_is_refused_before_io():
    hw = ThermalHardware(supports_heat=False)
    with pytest.raises(BackendUnavailable, match="heat"):
        run_sequence(hw, heating_sequence())
    assert hw.reads == 0 and not hw.commands


@pytest.mark.parametrize(
    "parameters,hot,expected_status",
    [({}, False, "done"), ({"max_seconds": 0.015}, False, "timeout"), ({}, True, "fault")],
)
def test_heat_is_typed_and_removed_on_completion_time_limit_and_temperature_abort(parameters, hot, expected_status):
    hw = ThermalHardware(supports_heat=True, hot=hot)
    result = run_sequence(hw, heating_sequence(), **parameters)
    assert result.status == expected_status
    active = hw.commands[0]
    assert ServoCommand.from_dict(active.to_dict()) == active
    assert active.d_axis_current[0] == 0.35
    assert active.mode_of("j1") == "stop"
    assert math.isnan(active.position[0])
    assert active.feedforward_effort[0] == 0.0
    assert hw.commands[-1].d_axis_current is None
    assert hw.commands[-1].mode_of("j1") == "stop"
    if hot:
        assert result.result.reason == "hot motor"


def test_heat_is_cleared_if_consumer_callback_fails():
    hw = ThermalHardware(supports_heat=True)

    def reject_sample(*_):
        raise RuntimeError("callback rejected sample")

    with pytest.raises(RuntimeError, match="callback rejected"):
        run_sequence(hw, heating_sequence(), on_tick=reject_sample)
    assert len(hw.commands) == 2
    assert hw.commands[0].d_axis_current[0] == 0.35
    assert hw.commands[1].d_axis_current is None and hw.commands[1].mode_of("j1") == "stop"


@pytest.mark.parametrize("current", [-0.1, math.inf])
def test_heat_current_must_be_finite_and_nonnegative(current):
    with pytest.raises(ValueError, match="d_axis_current"):
        ServoCommand(name=("j1",), position=[math.nan], mode=("stop",), d_axis_current=[current])


def test_heat_current_cannot_ride_on_a_position_command():
    with pytest.raises(ValueError, match="stop"):
        ServoCommand(name=("j1",), position=[0.0], d_axis_current=[0.35])
