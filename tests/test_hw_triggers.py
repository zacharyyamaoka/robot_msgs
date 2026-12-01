"""Belt moves and trigger waits in a HwCommandSequence (0.14, PEP 0002), on a device-free simulated clock."""

import json
import math

import pytest

from robot_msgs.control import (
    Capture, Command, Condition, ConveyorCommand, Detector, Emit, HwCommandSequence, HwStep, JointCommand,
    JointCommandSequence, Settled, SignalCondition, SignalDelta, WaitFor, check, run_hw_sequence,
)


class World:
    """A sim clock shared by every fake: sleep advances it and the belt integrates its velocity."""

    def __init__(self):
        self.t = 0.0
        self.belt = None

    def clock(self):
        return self.t

    def sleep(self, dt):
        if self.belt is not None:
            self.belt.position += self.belt.velocity * dt
        self.t += dt


class Belt:
    def __init__(self, world, log):
        self.world, self.log = world, log
        self.position = self.velocity = 0.0
        world.belt = self

    def convey(self, command):
        self.log.append(("convey", command.mode))
        if command.mode == "run":
            self.velocity = command.velocity
        elif command.mode == "stop":
            self.velocity = 0.0
        else:
            target = self.position + command.distance if command.mode == "move_by" else command.position
            self.world.t += abs(target - self.position) / command.speed
            self.position, self.velocity = target, 0.0

    def signals(self):
        return {"position_m": self.position, "velocity_m_s": self.velocity}


class Camera:
    """Sees a board at belt position `board_at` (m) whenever it is within `half_view` of the camera axis."""

    def __init__(self, world, log, *, axis=0.30, half_view=0.05, board_at=0.0):
        self.world, self.log = world, log
        self.axis, self.half_view, self.board_at = axis, half_view, board_at

    def capture(self):
        self.log.append("capture")
        board = self.board_at + self.world.belt.position
        return {"stamp": self.world.t, "board_offset_m": board - self.axis}


def corner_fraction(frame):
    offset = frame["board_offset_m"]
    visible = max(0.0, 1.0 - abs(offset) / 0.05)
    return {"corner_fraction": visible, "centre_offset_m": abs(offset) if visible > 0 else math.nan}


def seen(device="eye", fraction=0.9, tol=0.005):
    return (SignalCondition(f"{device}/corner_fraction", ">=", fraction),
            SignalCondition(f"{device}/centre_offset_m", "<=", tol))


def rig(**camera):
    world, log = World(), []
    belt = Belt(world, log)
    cam = Camera(world, log, **camera)
    return world, log, {"belt": belt, "cam": cam, "eye": Detector(cam, corner_fraction)}


DEVICES = {"belt": "conveyor", "cam": "camera", "eye": "sensor", "sweep": "trigger"}


def jog_until_seen(**wait):
    return HwCommandSequence(DEVICES, (
        HwStep("belt", ConveyorCommand.run(0.05)),
        HwStep("eye", WaitFor(seen(), name="board_seen", **{"timeout_s": 10.0, **wait})),
        HwStep("belt", ConveyorCommand.stop()),
        HwStep("cam", Capture("view")),
    ), "jog until seen")


def test_messages_round_trip_and_reject_bad_values():
    plan = jog_until_seen(fail_when=(SignalDelta("belt/position_m", 0.5),))
    assert HwCommandSequence.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    with pytest.raises(ValueError, match="needs velocity"):
        ConveyorCommand("run")
    with pytest.raises(ValueError, match="does not take"):
        ConveyorCommand("stop", velocity=1.0)
    with pytest.raises(ValueError, match="speed must be positive"):
        ConveyorCommand.move_by(0.1, 0.0)
    with pytest.raises(ValueError, match="timeout_s"):
        WaitFor(seen(), timeout_s=math.inf)
    with pytest.raises(ValueError, match="<device>/<name>"):
        WaitFor(SignalCondition("corner_fraction", ">=", 0.9), timeout_s=1.0)
    with pytest.raises(TypeError):
        WaitFor((lambda signals: True,), timeout_s=1.0)
    with pytest.raises(ValueError):
        Emit("a/b")


def test_check_names_signals_kinds_and_a_belt_left_running():
    assert check(jog_until_seen()) == []
    bad = HwCommandSequence(DEVICES, (
        HwStep("cam", ConveyorCommand.run(0.05)),
        HwStep("eye", WaitFor(SignalCondition("nobody/x", ">", 0), timeout_s=1.0)),
        HwStep("eye", Emit("x")),
    ))
    kinds = [kind for kind, _ in check(bad)]
    assert kinds == ["kind", "signal", "kind", "conveyor_running"]


def test_capture_after_belt_steps_still_needs_only_the_earlier_settled_arm():
    move = JointCommandSequence(name="clear", steps=(
        Command((JointCommand.to("hinge", 0.0, speed=1.0, max_effort=1.0),)),
        Condition(Settled(joints=("hinge",), speed=0.01, dwell=0.04), timeout=1.0),
    ))
    plan = HwCommandSequence({**DEVICES, "arm": "joints"}, (HwStep("arm", move), *jog_until_seen().steps))
    assert check(plan) == []
    unsettled = plan.replace(steps=plan.steps[1:])
    assert [kind for kind, _ in check(unsettled)] == ["capture_settle"]


def test_runs_the_belt_until_the_detector_fires_then_captures_with_the_belt_position():
    world, log, devices = rig()
    recording = run_hw_sequence(devices, jog_until_seen(), clock=world.clock, sleep=world.sleep)
    assert recording.status == "done", recording.reason
    fired = recording.triggers[0]
    assert (fired.name, fired.outcome, fired.step) == ("board_seen", "fired", 2)
    assert fired.signals["eye/corner_fraction"] >= 0.9 and fired.signals["eye/centre_offset_m"] <= 0.005
    position = recording.captures["view"].signals["belt/position_m"]
    assert 0.295 <= position <= 0.305  # the board stopped centred under the camera axis at 0.30 m
    assert recording.captures["view"].signals["belt/velocity_m_s"] == 0.0
    assert log[0] == ("convey", "run") and ("convey", "stop") in log


def test_timeout_aborts_with_evidence_and_stops_the_belt():
    world, log, devices = rig(board_at=-5.0)  # the board never reaches the camera in 2 s
    recording = run_hw_sequence(devices, jog_until_seen(timeout_s=2.0), clock=world.clock, sleep=world.sleep)
    assert recording.status == "aborted"
    assert "board_seen" in recording.reason and "timed out after 2 s" in recording.reason
    assert "eye/corner_fraction=0" in recording.reason
    assert recording.triggers[-1].outcome == "timeout"
    assert log[-1] == ("convey", "stop") and devices["belt"].velocity == 0.0
    assert "view" not in recording.captures


def test_on_timeout_continue_records_and_goes_on():
    world, _, devices = rig(board_at=-5.0)
    plan = jog_until_seen(timeout_s=1.0, on_timeout="continue")
    recording = run_hw_sequence(devices, plan, clock=world.clock, sleep=world.sleep)
    assert recording.status == "done" and recording.triggers[0].outcome == "timeout"
    assert "view" in recording.captures


def test_a_travel_budget_fails_before_the_timeout():
    world, _, devices = rig(board_at=-5.0)
    plan = jog_until_seen(timeout_s=60.0, fail_when=(SignalDelta("belt/position_m", 0.2),))
    recording = run_hw_sequence(devices, plan, clock=world.clock, sleep=world.sleep)
    assert recording.status == "aborted" and "fail_when belt/position_m held" in recording.reason
    assert recording.triggers[-1].outcome == "failed"
    assert 0.2 <= recording.triggers[-1].signals["belt/position_m"] < 0.21
    assert world.t < 5.0 and devices["belt"].velocity == 0.0


def test_emitted_triggers_are_counted_signals_and_reach_a_bound_device():
    world, _, devices = rig()
    sent = []
    devices["sweep"] = type("Line", (), {"emit": lambda self, name, payload: sent.append((name, payload))})()
    plan = HwCommandSequence(DEVICES, (
        HwStep("sweep", Emit("go", {"pass": 1})),
        HwStep("sweep", WaitFor(SignalCondition("sweep/go", ">=", 1), timeout_s=0.1, name="saw go")),
    ))
    recording = run_hw_sequence(devices, plan, clock=world.clock, sleep=world.sleep)
    assert recording.status == "done", recording.reason
    assert sent == [("go", {"pass": 1})]
    assert [t.outcome for t in recording.triggers] == ["emitted", "fired"]
    assert recording.triggers[0].payload == {"pass": 1}
    # an unbound trigger channel is the runner's own
    del devices["sweep"]
    assert run_hw_sequence(devices, plan, clock=world.clock, sleep=world.sleep).status == "done"


def test_a_missing_sensor_aborts_before_any_io_and_a_raising_detector_stops_the_belt():
    world, log, devices = rig()
    del devices["eye"]
    recording = run_hw_sequence(devices, jog_until_seen(), clock=world.clock, sleep=world.sleep)
    assert recording.status == "aborted" and "'eye'" in recording.reason and log == []

    def broken(frame):
        raise OSError("camera unplugged")

    world, log, devices = rig()
    devices["eye"] = Detector(devices["cam"], broken)
    recording = run_hw_sequence(devices, jog_until_seen(), clock=world.clock, sleep=world.sleep)
    assert recording.status == "aborted" and "camera unplugged" in recording.reason
    assert log[-1] == ("convey", "stop")
