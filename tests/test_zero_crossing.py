"""ZeroCrossing: a sequence that measures a hanging joint's bottom (two-way sweep, mean torque's zero), cross-checks it with releases,
and defines it, or refuses naming why. Pure math first, then the controller on a small analytic pendulum (gravity, Coulomb friction,
viscous damping, a capped PD board), its bottom hidden from the sequence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robot_msgs.control import (
    Command,
    Condition,
    JointCommandController,
    JointCommandSequence,
    Record,
    ServoState,
    ZeroCrossing,
)
from robot_msgs.control import helpers as h
from robot_msgs.control.joint_command import Settled
from robot_msgs.control.zero_crossing import release_zero, sweep_zero
from robot_msgs.std import Header

DEG = math.pi / 180.0
BOTTOM = 3.7 * DEG
G, FC, B, I = 4.66, 0.75, 0.15, 0.122
KP, KD, CAP = 31.8, 0.64, 3.0


def curve(direction: int, bottom: float = BOTTOM, offset: float = 0.0):
    return [(q, G * math.sin(q - bottom) + direction * FC + offset) for q in np.linspace(bottom - 15 * DEG, bottom + 15 * DEG, 600)]


OPTIONS = dict(trim_rad=2 * DEG, bin_rad=0.5 * DEG, saturated_nm=10.0, window_rad=6 * DEG)


def test_the_mean_of_up_and_down_crosses_zero_at_the_bottom_and_one_curve_does_not():
    found = sweep_zero(curve(+1), curve(-1), **OPTIONS)
    assert found["bottom_rad"] == pytest.approx(BOTTOM, abs=1e-6)
    assert found["friction_nm"] == pytest.approx(FC, abs=1e-6) and found["gravity_nm"] == pytest.approx(G, rel=1e-3)
    up_only = sweep_zero(curve(+1), curve(+1), **OPTIONS)
    assert abs(up_only["bottom_rad"] - BOTTOM) > math.asin(FC / G) * 0.9  # one curve is off by the friction band


def test_a_bottom_outside_the_sweep_is_refused():
    assert "refused" in sweep_zero(curve(+1, bottom=40 * DEG)[:100], curve(-1, bottom=40 * DEG)[:100], **OPTIONS)


def test_releases_fit_the_swing_model_and_need_three_that_swung():
    k, c = 0.68, 14.9 * DEG
    rows = [(s, BOTTOM + s * a * DEG, BOTTOM + s * c - k * s * a * DEG) for s, a in ((1, 26), (-1, 14), (1, 26), (-1, 21))]
    assert release_zero(rows, min_swing_rad=DEG)["bottom_rad"] == pytest.approx(BOTTOM, abs=1e-9)
    still = [(s, a, a) for s, a, _ in rows[:2]] + rows[2:]
    assert "refused" in release_zero(still, min_swing_rad=DEG)


class Pendulum:
    """I q'' = tau - G sin(q - bottom) - B q' - FC tanh(q' / 0.01); tau = the capped PD; effort reads tau (+ `offset`)."""

    def __init__(self, q: float, offset: float = 0.0) -> None:
        self.q, self.qd, self.t, self.offset, self.tau = q, 0.0, 0.0, offset, 0.0
        self.defines: list[dict] = []

    def read(self) -> ServoState:
        return ServoState(name=("hinge",), position=np.array([self.q]), velocity=np.array([self.qd]),
                          effort=np.array([self.tau + self.offset]), header=Header(stamp=self.t))

    def step(self, command, defines, dt=0.01, substeps=20) -> None:
        if defines:
            self.defines.append(dict(defines))
        mode = command.mode[0] if command.mode is not None else "position"
        target = float(command.position[0])
        cap = CAP if command.max_effort is None or not math.isfinite(command.max_effort[0]) else min(CAP, command.max_effort[0])
        for _ in range(substeps):
            if mode != "position" or not math.isfinite(target) or cap == 0.0:
                tau = 0.0
            else:
                velocity = 0.0 if command.velocity is None or not math.isfinite(command.velocity[0]) else command.velocity[0]
                tau = max(-cap, min(cap, KP * (target - self.q) + KD * (velocity - self.qd)))
            self.tau = tau
            qdd = (tau - G * math.sin(self.q - BOTTOM) - B * self.qd - FC * math.tanh(self.qd / 0.01)) / I
            self.qd += qdd * dt / substeps
            self.q += self.qd * dt / substeps
        self.t += dt


def homing_sequence(agree: float | None) -> JointCommandSequence:
    j, fast, slow, cap, tol = "hinge", 10 * DEG, 4 * DEG, CAP, 10 * DEG
    rest = Settled(joints=(j,), speed=0.05 * DEG, dwell=1.0)

    def move(distance, speed, name, sample=None):
        command, condition = h.move_by(j, distance, speed, cap, tolerance=tol, name=name)
        return [command, condition if sample is None else Condition(condition.until, timeout=condition.timeout, name=name,
                                                                   sample=Record(j, sample))]

    steps = [h.limp(j), Condition((rest,), timeout=60, name="hang"), h.hold(j, cap),
             move(-18 * DEG, fast, "start"), move(36 * DEG, slow, "up", "up"), move(-36 * DEG, slow, "down", "down"),
             move(18 * DEG, fast, "back")]
    tags = ("a+", "r+", "a-", "r-")
    if agree is not None:
        for lift in (20, 28):
            for side, (released, landed) in ((1, tags[:2]), (-1, tags[2:])):
                steps += [h.hold(j, cap), move(side * lift * DEG, fast, f"lift {side} {lift}"),
                          Condition((Settled(joints=(j,), speed=0.5 * DEG, dwell=0.3),), timeout=20, record=Record(j, released),
                                    name=f"still {side} {lift}"),
                          h.limp(j), Condition((rest,), timeout=60, record=Record(j, landed), name=f"settle {side} {lift}")]
    zero = ZeroCrossing(j, "up", "down", define=0.0, saturated=0.97 * cap, window=6 * DEG, releases=tags if agree else (),
                        agree=agree)
    steps.append(Command((), reduce=zero, name="define"))
    return JointCommandSequence(name="home hinge", steps=steps)


def run(sequence, plant):
    controller = JointCommandController(("hinge",))
    goal = controller.submit(sequence)
    state = plant.read()
    while controller.status == "executing" and plant.t < 300:
        tick = controller.tick(state, 0.01)
        plant.step(tick.command, tick.defines)
        state = plant.read()
    return controller.result(goal)


def test_the_sequence_finds_the_hidden_bottom_cross_checks_it_and_defines_it():
    plant = Pendulum(BOTTOM + 6 * DEG)
    result = run(homing_sequence(agree=0.5 * DEG), plant)
    assert result.status == "done", result.reason
    report = result.zeros["hinge"]
    assert abs(report.zero - BOTTOM) < 0.1 * DEG
    assert abs(report.releases["bottom_rad"] - BOTTOM) < 0.25 * DEG and report.defined == 0.0
    # one define, and it makes the bottom read 0: value = measured now - zero
    assert len(plant.defines) == 1 and plant.defines[0]["hinge"] == pytest.approx(plant.q - report.zero, abs=0.02 * DEG)


def test_a_torque_offset_is_refused_by_the_cross_check_and_passes_without_it():
    refused = run(homing_sequence(agree=0.5 * DEG), Pendulum(BOTTOM + 6 * DEG, offset=0.3))
    assert refused.status == "aborted" and "the releases put it" in refused.reason
    assert not math.isnan(refused.zeros["hinge"].disagreement) and refused.zeros["hinge"].defined is None
    unchecked = run(homing_sequence(agree=None), Pendulum(BOTTOM + 6 * DEG, offset=0.3))
    assert unchecked.status == "done" and abs(unchecked.zeros["hinge"].zero - BOTTOM) > 1.0 * DEG
