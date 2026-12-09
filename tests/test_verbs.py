"""robot_msgs.control.verbs (hwc/1): the same small verbs for a CLI and an agent, writing only through the interface."""

from __future__ import annotations

import math

import numpy as np
import pytest
from test_hardware_interface_channels import built

from robot_msgs.control import HardwareInterface, JointTable, Servo, ServoCommand, ServoState, verbs

TABLE = JointTable(bus="sim", joints={"a": Servo(can_id=1), "b": Servo(can_id=2, sign=-1.0, offset_rad=0.3)})


class Recorder:
    """Measured = commanded for `position` rows; `stop` / `brake` rows keep the position. Records every write."""

    simulated, period_s = True, 0.01

    def __init__(self) -> None:
        self.q = {TABLE.key("a"): 0.2, TABLE.key("b"): -0.1}
        self.writes: list[ServoCommand] = []

    def read(self) -> ServoState:
        keys = tuple(self.q)
        return ServoState(name=keys, position=np.array([self.q[k] for k in keys]), velocity=np.zeros(len(keys)))

    def write(self, command: ServoCommand, defines=None) -> None:
        self.writes.append(command)
        for index, key in enumerate(command.name):
            if command.mode_of(key) == "position":
                self.q[key] = float(command.position[index])


def opened() -> HardwareInterface:
    return HardwareInterface(TABLE, backend=Recorder())


def joint_position(hw: HardwareInterface, joint: str) -> float:
    state = hw.read()
    return float(state.position[state.name.index(joint)])


def test_disable_writes_mode_stop_and_brake_writes_mode_brake():
    hw = opened()
    command = verbs.disable(hw)
    assert command.name == ("a", "b") and command.mode == ("stop", "stop")
    assert hw.backend.writes[-1].mode == ("stop", "stop")
    assert verbs.brake(hw, ["b"]).mode == ("brake",) and hw.backend.writes[-1].name == (TABLE.key("b"),)


def test_enable_holds_the_measured_position():
    hw = opened()
    before = {joint: joint_position(hw, joint) for joint in ("a", "b")}
    command = verbs.enable(hw)
    assert command.mode == ("position", "position")
    assert np.allclose(command.position, [before["a"], before["b"]]) and np.all(command.velocity == 0.0)
    assert {joint: joint_position(hw, joint) for joint in ("a", "b")} == pytest.approx(before)


def test_jog_ramps_at_speed_and_ends_on_the_target():
    hw = opened()
    start = joint_position(hw, "b")
    delta, speed = 0.1, 0.5
    writes_before = len(hw.backend.writes)
    final = verbs.jog(hw, "b", delta, speed=speed)
    ramp_steps = math.ceil(abs(delta) / speed / hw.period_s)
    assert ramp_steps == 20
    written = hw.backend.writes[writes_before:]
    assert len(written) == ramp_steps + 1  # the ramp, then one hold at the target
    assert all(w.name == (TABLE.key("b"),) for w in written)
    assert float(final.position[final.name.index("b")]) == pytest.approx(start + delta, abs=1e-9)
    assert joint_position(hw, "a") == pytest.approx(0.2)  # the other joint untouched
    # each ramp step moves at most speed * period
    positions = [start] + [TABLE.to_joints(ServoState(name=w.name, position=w.position)).position[0] for w in written]
    assert max(abs(b - a) for a, b in zip(positions, positions[1:], strict=False)) <= speed * hw.period_s + 1e-12


def test_jog_requires_a_positive_speed():
    hw = opened()
    with pytest.raises(TypeError):
        verbs.jog(hw, "a", 0.1)  # type: ignore[call-arg]  speed is required: no agent-picked default
    with pytest.raises(ValueError, match="speed"):
        verbs.jog(hw, "a", 0.1, speed=0.0)


def test_zero_makes_the_next_read_equal_at_and_returns_the_offset():
    hw = opened()
    offsets = verbs.zero(hw, "b", at=1.0)
    assert set(offsets) == {"b"}
    assert joint_position(hw, "b") == pytest.approx(1.0)
    assert hw.joints.joints["b"].offset_rad == pytest.approx(offsets["b"])
    assert len(hw.backend.writes) == 0  # data, not a board write
    verbs.zero(hw, "a")
    assert joint_position(hw, "a") == pytest.approx(0.0)


def test_home_runs_the_routine_when_given():
    hw = opened()
    seen = []
    assert verbs.home(hw, speed=1.0, routine=lambda h: seen.append(h) or "homed") == "homed"
    assert seen == [hw]


def test_home_ramps_to_a_pose():
    hw = opened()
    final = verbs.home(hw, {"a": 0.0, "b": 0.5}, speed=1.0)
    assert dict(zip(final.name, final.position, strict=True)) == pytest.approx({"a": 0.0, "b": 0.5})


def test_home_without_a_pose_uses_the_component_homes():
    from test_hardware_folder import FIXTURE
    from test_hardware_interface_identity import TwoJointConfig

    hw = HardwareInterface.from_hardware_folder(FIXTURE, TwoJointConfig())
    final = verbs.home(hw, speed=2.0)
    assert dict(zip(final.name, final.position, strict=True)) == pytest.approx({"shoulder": 0.25, "slide": 0.0})
    with pytest.raises(ValueError, match="pose"):
        verbs.home(opened(), speed=1.0)


def test_set_config_round_trips():
    hw = built()
    assert verbs.set_config(hw, cap_nm=2.5) == {"cap_nm": 2.5}
    assert float(hw.settings()["cap_nm"]) == 2.5
