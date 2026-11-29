"""Device-free mixed runner gates. Stubs clock, position and I/O independently."""

import json
import math
from types import SimpleNamespace

import pytest

from robot_msgs.control import (
    Capture, Command, Condition, Configure, GripperCommand, HwCommandSequence,
    HwStep, JointCommand, JointCommandSequence, ServoState, Settled, run_hw_sequence,
)
from robot_msgs.fiducial import FiducialArray
from robot_msgs.sensor import JointState
from robot_msgs.std import Header


class Arm:
    simulated = True
    period_s = 0.01
    joint_names = ("hinge",)

    def __init__(self, operations, *, velocity=0.001):
        self.operations = operations
        self.velocity = velocity
        self.position = self.time = 0.0

    def read(self):
        self.operations.append("state")
        return ServoState(
            name=self.joint_names, position=[self.position], velocity=[self.velocity],
            header=Header(stamp=self.time),
        )

    def write(self, command, defines):
        self.operations.append("move")
        self.position = float(command.position[0])
        self.time += self.period_s


class Camera:
    def __init__(self, operations, clock):
        self.operations = operations
        self.clock = clock

    def configure(self, **settings):
        self.operations.append(("configure", settings))
        return settings

    def capture(self):
        self.operations.append("capture")
        return FiducialArray(header=Header(stamp=self.clock(), frame_id="camera"))


def move(*, timeout=0.2):
    return JointCommandSequence(name="stop", steps=(
        Command((JointCommand.to("hinge", 0.02, speed=1.0, max_effort=1.0),)),
        Condition(Settled(joints=("hinge",), speed=0.01, dwell=0.04), timeout=timeout),
    ))


def test_union_is_closed_and_round_trips_across_json():
    with pytest.raises(TypeError, match="message"):
        HwStep("cam", {"op": "capture"})
    plan = HwCommandSequence(
        {"cam": "camera", "arm": "joints", "jaw": "gripper"},
        (HwStep("cam", Configure("exposure_us", 2000)), HwStep("arm", move()),
         HwStep("cam", Capture("specimen")), HwStep("jaw", GripperCommand(0.018, 5.0))),
        "inspect",
    )
    assert HwCommandSequence.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan


def test_blocks_and_records_measurements_and_readbacks():
    operations = []
    arm = Arm(operations)
    camera = Camera(operations, lambda: arm.time)
    gripper = type("Gripper", (), {"grip": lambda self, command: operations.append(command)})()
    jaw = GripperCommand(0.018, 5.0)
    plan = HwCommandSequence(
        {"arm": "joints", "cam": "camera", "jaw": "gripper"},
        (HwStep("cam", Configure("exposure_us", 2000)), HwStep("arm", move()),
         HwStep("cam", Capture("specimen")), HwStep("jaw", jaw)),
    )
    recording = run_hw_sequence({"arm": arm, "cam": camera, "jaw": gripper}, plan)
    assert recording.status == "done"
    assert [run.name for run in recording.runs] == ["stop"]
    assert operations[0] == ("configure", {"exposure_us": 2000})
    assert "move" in operations[1:-2]
    assert operations[-2:] == ["capture", jaw]
    captured = recording.captures["specimen"]
    assert isinstance(captured.joint_state, JointState)
    assert captured.joint_state.name == arm.joint_names
    assert captured.joint_state.position.tolist() == [arm.position]
    assert math.isclose(captured.stamp, arm.time)
    assert math.isclose(captured.settle_residual, 0.001)
    assert captured.frame.header.stamp == captured.stamp
    assert captured.settings == {"exposure_us": 2000}
    assert recording.configurations[0].readback == {"exposure_us": 2000}
    with pytest.raises(TypeError):
        recording.captures["specimen"] = None


def test_invalid_late_step_does_no_io_and_timeout_stops_before_capture():
    operations = []
    arm = Arm(operations, velocity=1.0)
    camera = Camera(operations, lambda: arm.time)
    plan = HwCommandSequence(
        {"arm": "joints", "cam": "camera"},
        (HwStep("arm", move(timeout=0.05)), HwStep("cam", Capture("view"))),
    )
    invalid = run_hw_sequence({"arm": arm}, plan)
    assert invalid.status == "aborted" and "cam" in invalid.reason
    duplicate = plan.replace(steps=plan.steps + plan.steps)
    assert run_hw_sequence({"arm": arm, "cam": camera}, duplicate).status == "aborted"
    assert operations == []
    fault = run_hw_sequence({"arm": arm, "cam": camera}, plan)
    assert fault.status == "aborted" and fault.reason
    assert len(fault.runs) == 1
    assert "capture" not in operations


def test_later_joint_wrapper_without_write_refuses_before_first_capture():
    operations = []
    arm = Arm(operations)
    wrapper = SimpleNamespace(backend=arm, joint_names=arm.joint_names, period_s=arm.period_s)
    plan = HwCommandSequence({"arm": "joints", "cam": "camera", "arm2": "joints"}, (
        HwStep("arm", move()), HwStep("cam", Capture("first")), HwStep("arm2", move()),
    ))
    devices = {"arm": arm, "cam": Camera(operations, lambda: 0), "arm2": wrapper}
    recording = run_hw_sequence(devices, plan)
    assert recording.status == "aborted" and "arm2" in recording.reason
    assert operations == []


def test_post_write_motion_refuses_the_capture_even_after_settle():
    operations = []
    arm = Arm(operations)
    original_write = arm.write

    def write(command, defines):
        original_write(command, defines)
        if arm.time >= 0.05:
            arm.velocity = 1.0

    arm.write = write
    camera = Camera(operations, lambda: arm.time)
    plan = HwCommandSequence({"arm": "joints", "cam": "camera"},
                             (HwStep("arm", move()), HwStep("cam", Capture("unstable"))))
    recording = run_hw_sequence({"arm": arm, "cam": camera}, plan)
    assert recording.status == "aborted"
    assert recording.runs[0].status == "done"
    assert "settle" in recording.reason and "capture" not in operations


def test_camera_only_settings_are_captured_at_each_exposure():
    operations = []
    camera = Camera(operations, lambda: 7.0)
    plan = HwCommandSequence({"cam": "camera"}, (
        HwStep("cam", Configure("exposure_us", 1000)), HwStep("cam", Capture("short")),
        HwStep("cam", Configure("exposure_us", 4000)), HwStep("cam", Capture("long")),
    ))
    recorded = run_hw_sequence({"cam": camera}, plan)
    assert recorded.status == "done"
    assert recorded.captures["short"].settings == {"exposure_us": 1000}
    assert recorded.captures["long"].settings == {"exposure_us": 4000}
    assert recorded.captures["long"].joint_state is None
    assert recorded.captures["long"].settle_residual is None


def test_a_rejected_setting_retains_earlier_evidence_and_stops():
    class LimitedCamera(Camera):
        def configure(self, **values):
            if values["exposure_us"] > 1000:
                raise ValueError("above exposure limit")
            return super().configure(**values)

    operations = []
    plan = HwCommandSequence({"cam": "camera"}, (
        HwStep("cam", Configure("exposure_us", 1000)), HwStep("cam", Capture("short")),
        HwStep("cam", Configure("exposure_us", 4000)), HwStep("cam", Capture("long")),
    ))
    recording = run_hw_sequence({"cam": LimitedCamera(operations, lambda: 0.0)}, plan)
    assert recording.status == "aborted" and "above exposure limit" in recording.reason
    assert tuple(recording.captures) == ("short",)
    assert len(recording.configurations) == 1
