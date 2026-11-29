"""Device-free contracts for the data that pure skills receive."""

import json
from dataclasses import FrozenInstanceError, dataclass

import pytest

from robot_msgs.control import JointTable, Servo, ServoState
from robot_msgs.robot import ObservedState, RobotConfig, RobotCopy
from robot_msgs.std import Header
from robot_msgs.vision import Sighting


@pytest.fixture
def table():
    return JointTable(
        bus="sim",
        joints={
            "shoulder": Servo(can_id=11, sign=-1, offset_rad=0.125),
            "claw": Servo(can_id=12, offset_rad=0.25),
        },
    )


def test_observed_raw_servo_state_uses_the_joint_frame(table):
    header = Header(stamp=5.25, frame_id="arm", meta={"source": "recorded torque sweep"})
    raw = ServoState(
        name=("sim#12", "sim#11"),
        position=[0.5, -0.25],
        velocity=[0.125, -0.5],
        effort=[2.0, -3.0],
        header=header,
    )
    observed = ObservedState.from_servo_state(raw, table)
    assert observed.joints.name == ("claw", "shoulder")
    assert observed.joints.position.tolist() == [0.75, 0.375]
    assert observed.joints.velocity.tolist() == [0.125, 0.5]
    assert observed.joints.effort.tolist() == [2.0, 3.0]
    assert observed.joints.header == header
    assert observed.source == "recorded torque sweep"
    assert observed.homed == {"claw": False, "shoulder": False}
    assert ObservedState.from_dict(json.loads(json.dumps(observed.to_dict()))) == observed


def test_joint_named_sample_preserves_its_frame_and_optional_channels(table):
    sample = ServoState(name=("shoulder",), position=[0.75])
    observed = ObservedState.from_servo_state(sample, table)
    assert observed.joints == sample.joint_state()
    assert observed.source == "servo_state"
    assert observed.homed == {"shoulder": False}

    evidence = {"shoulder": True}
    verified = observed.replace(homed=evidence)
    evidence["shoulder"] = False
    assert verified.homed == {"shoulder": True}


def test_robot_copy_keeps_native_description_and_calibrated_parameters(table):
    @dataclass(frozen=True)
    class Description:
        name: str

    description = Description("two-joint fixture")
    config = RobotConfig(components={"joints": table}, name="example arm")
    parameters = {"damping": 0.375}
    robot_copy = RobotCopy(description, config, parameters)
    parameters["damping"] = 9.0

    assert robot_copy.description is description
    assert robot_copy.config is config
    assert robot_copy.parameters == {"damping": 0.375}
    assert RobotCopy(description, config, None).parameters is None
    with pytest.raises(TypeError):
        robot_copy.parameters["damping"] = 1.0
    with pytest.raises(FrozenInstanceError):
        robot_copy.config = RobotConfig()


def test_sighting_preserves_read_only_records_and_duplicate_refusal_names():
    centre = [0.25, -0.125, 0.0625]
    item = {
        "id": "item_1",
        "centre_arm_base_m": centre,
        "sighting": {"yaw_free": True, "dtype": "recorded item"},
    }
    refusals = [
        {"name": "NO_GEOMETRY", "why": "centre is occluded", "id": "item_2"},
        {"name": "NO_GEOMETRY", "why": "clipped by the camera", "id": "item_3"},
    ]
    look = Sighting([item], "base_link", 12.5, refusals)
    centre[0] = 900.0
    refusals[0]["why"] = "modified after construction"

    assert look.items[0]["centre_arm_base_m"] == (0.25, -0.125, 0.0625)
    assert look.refusals[0]["why"] == "centre is occluded"
    assert [refusal["name"] for refusal in look.refusals] == ["NO_GEOMETRY", "NO_GEOMETRY"]
    assert look.base_frame == "base_link"
    assert look.stamp == 12.5
    assert Sighting.from_dict(json.loads(json.dumps(look.to_dict()))) == look
    with pytest.raises(TypeError):
        look.items[0]["sighting"]["yaw_free"] = False


def test_empty_sighting_retains_frame_and_time():
    assert Sighting([], "base_link", 5.0, []).items == ()
