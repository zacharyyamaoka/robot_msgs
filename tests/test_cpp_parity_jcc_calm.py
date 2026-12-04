"""Parity, calm fuzz: JointCommandControllerCpp against JointCommandController with few interruptions, so long waits
reach their default timeouts (1.5 x expected + 1 s), ramps finish and experiments run out. Added after a mutation of the
C++ timeout margin (1.0 -> 1.01 s) passed the busy fuzz of test_cpp_parity_jcc.py, whose sequences are preempted first."""

import random

import numpy as np
import pytest

from robot_msgs.control.joint_command_controller import JointCommandController
from robot_msgs.control.joint_command_controller_cpp import JointCommandControllerCpp

from jcc_lockstep import Lockstep
from test_cpp_parity_jcc import Plant, _sequence

assert issubclass(JointCommandControllerCpp, JointCommandController)


@pytest.mark.parametrize("seed", range(40))
def test_calm_fuzz_lockstep(seed):
    rng = random.Random(1000 + seed)
    names = tuple(f"j{i}" for i in range(rng.randint(1, 3)))
    plant = Plant(names, rng)
    jcc = Lockstep(names)
    box: dict = {}
    for k in range(700):
        if k == 0 or (jcc.status != "executing" and rng.random() < 0.05):
            try:
                jcc.submit(_sequence(rng, names, plant, box))
            except (ValueError, TypeError):
                pass
        out = jcc.tick(plant.read(), 0.01)
        for request in out.follows:
            jcc.follow_status(request.id, "running" if rng.random() < 0.97 else "done")
        plant.step(out.command, out.defines, 0.01)
    assert np.isfinite(plant.q).all()
