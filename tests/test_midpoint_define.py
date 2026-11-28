"""Reduce(other_tag=...) + helpers.find_both_hardstops: a bidirectional stop home defines its zero INSIDE the sequence
(the Homing Agent track's request, 2026-11-28: the UR5e lane's stop_bidir reads the midpoint of both stops). Held:
the midpoint is defined, a press's compliance cancels, a span that is off refuses (a false stop), a moving stop refuses,
and a missing side aborts - each without a define."""

import math

import numpy as np
import pytest

from robot_msgs.control import JointCommandController, JointCommandSequence, PRIMITIVES
from robot_msgs.control import helpers as h
from robot_msgs.control.primitives import Reduce

from test_joint_command_controller import Plant, run

LOW, HIGH = -0.4, 0.3  # the true stops (rad); the midpoint is -0.05


class CompliantPlant(Plant):
    """Stops that give: a press of tau N.m sinks `compliance` rad/N.m past the stop (a one-sided touch reads it)."""

    def __init__(self, compliance=0.01, **kw):
        super().__init__(**kw)
        self.compliance = compliance

    def step(self, command, defines, dt=0.01, substeps=20):
        low, high = self.stops["j"]
        give = self.compliance * abs(float(self.tau[0]))
        self.stops["j"] = (low - give, high + give)
        try:
            super().step(command, defines, dt, substeps)
        finally:
            self.stops["j"] = (low, high)


def home(plant, **kw):
    jcc = JointCommandController(("j",))
    goal = jcc.submit(JointCommandSequence(steps=[h.find_both_hardstops("j", +1, 0.3, 3.0, 1.2, **kw)]), client="t")
    _, defined = run(jcc, plant, 20.0)
    return jcc.result(goal), defined


def test_helper_returns_primitives_and_ends_in_one_midpoint_reduce():
    parts = h.find_both_hardstops("j", -1, 0.3, 3.0, 1.2, define=0.0, span=0.7, span_tolerance=0.01, repeats=2)
    assert all(isinstance(p, PRIMITIVES) for p in parts)
    reduces = [p.reduce for p in parts if getattr(p, "reduce", None) is not None]
    assert reduces[-1].other_tag == reduces[0].tag and reduces[-1].define == 0.0 and reduces[-1].span == 0.7


def test_defines_so_the_midpoint_reads_define():
    plant = Plant(stops={"j": (LOW, HIGH)})
    plant.offset[:] = 0.25  # the board frame is wrong by 0.25 rad
    result, defined = home(plant, define=0.0, span=0.7, span_tolerance=math.radians(0.5))
    assert result.status == "done", result.reason
    report = result.hardstops["j"]
    assert report.defined == 0.0 and abs(report.span - 0.7) < 1e-3 and "j" in defined
    # truth midpoint -0.05 now reads 0: board = truth + 0.05
    assert abs(plant.offset[0] - 0.05) < math.radians(0.05)


def test_the_midpoint_cancels_press_compliance_a_one_sided_touch_does_not():
    plant = CompliantPlant(compliance=0.01, stops={"j": (LOW, HIGH)})
    result, _ = home(plant, define=0.0)
    assert result.status == "done", result.reason
    mid_err = plant.offset[0] - 0.05
    one = CompliantPlant(compliance=0.01, stops={"j": (LOW, HIGH)})
    jcc = JointCommandController(("j",))
    goal = jcc.submit(JointCommandSequence(steps=[h.find_hardstop("j", +1, 0.3, 3.0, 1.2, define=HIGH)]), client="t")
    run(jcc, one, 10.0)
    assert jcc.result(goal).status == "done"
    one_err = one.offset[0] - 0.0  # define HIGH at the true HIGH: offset should be 0
    assert abs(mid_err) < math.radians(0.05) < abs(one_err), (math.degrees(mid_err), math.degrees(one_err))


def test_a_span_that_is_off_refuses_with_no_define():
    plant = Plant(stops={"j": (LOW, HIGH)})
    result, defined = home(plant, define=0.0, span=0.6, span_tolerance=math.radians(0.5))
    assert result.status == "aborted" and "false stop" in result.reason
    assert result.hardstops["j"].defined is None and result.hardstops["j"].refused and not defined


def test_a_stop_that_moves_between_touches_refuses():
    plant = Plant(stops={"j": (LOW, HIGH)})
    jcc = JointCommandController(("j",))
    goal = jcc.submit(JointCommandSequence(steps=[h.find_both_hardstops("j", +1, 0.3, 3.0, 1.2, define=0.0, repeats=3)]),
                      client="t")
    run(jcc, plant, 3.0)
    plant.stops["j"] = (LOW, HIGH + 0.01)
    _, defined = run(jcc, plant, 25.0)
    assert jcc.result(goal).status == "aborted" and "spread" in jcc.result(goal).reason and not defined


def test_no_second_stop_aborts_without_a_define():
    plant = Plant(stops={"j": (-3.0, HIGH)})  # nothing within max_travel the other way
    result, defined = home(plant, define=0.0)
    assert result.status == "aborted" and "no contact" in result.reason and not defined


def test_reduce_validates_its_midpoint_fields():
    with pytest.raises(ValueError):
        Reduce("j", "a", other_tag="a")
    with pytest.raises(ValueError):
        Reduce("j", "a", span=0.5, span_tolerance=0.01)  # no other_tag
    with pytest.raises(ValueError):
        Reduce("j", "a", other_tag="b", span=0.5)  # span without its tolerance
    assert Reduce("j", "a").other_tag is None  # the one-stop default is unchanged
