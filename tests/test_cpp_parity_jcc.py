"""Parity: JointCommandControllerCpp (C++ owns the tick-path state) against the Python JointCommandController, bit for bit
after every call, state and refusals included.

Three rulers, all read-only for the port:

1. every existing robot_msgs test that builds a JointCommandController runs again with each one a jcc_lockstep.Lockstep
   (both sides, compared after every call: tick output, status, every result so far, raised exceptions);
2. seeded fuzz runs on a multi-joint plant: random sequences of every JointCommand mode and every predicate, preempts,
   sends, stops, board faults, watchdog timeouts, fault codes, external follows reported at random;
3. the surface: same outside, a subclass the ControllerManager recognizes, the language row counts here.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_msgs.control import (
    Command,
    Condition,
    ControllerManager,
    Delay,
    EffortStall,
    Elapsed,
    FailWhen,
    FollowEnded,
    InCollision,
    JointCommand,
    JointCommandSequence,
    Reached,
    Record,
    Reduce,
    ServoCommand,
    ServoState,
    Settled,
    Stall,
    TravelEnd,
)
from robot_msgs.control.joint_command_controller import FaultPolicy
from robot_msgs.control.primitives import Above, Below, Drift, RelaySwitches, Ringing, TrackingError
from robot_msgs.control.excitation import Excitation
from robot_msgs.control.joint_command_controller import JointCommandController
from robot_msgs.control.joint_command_controller_cpp import JointCommandControllerCpp, cpp_available
from robot_msgs.std import Header
from robot_msgs.trajectory import JointTrajectory

from jcc_lockstep import Lockstep, same

TESTS = Path(__file__).resolve().parent
EXISTING = (
    "test_joint_command_controller.py",
    "test_joint_command_gains.py",
    "test_controller_manager.py",
    "test_follow_via.py",
    "test_excitation.py",
    "test_fault_policy.py",
    "test_midpoint_define.py",
    "test_predicates_0_9.py",
    "test_records.py",
    "test_settled_by_position.py",
    "test_zero_crossing.py",
    "test_run_sequence.py",
    "test_play_sequence.py",
    "test_hardware_interface.py",
    "test_joint_table.py",
    "test_recipe_metadata.py",
)


# ── 1. the existing tests, in lockstep ─────────────────────────────────────────────────────────────────────────────


def test_existing_jcc_tests_pass_in_lockstep(tmp_path):
    counts = tmp_path / "counts.json"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")]),
               JCC_LOCKSTEP_COUNTS=str(counts))
    files = [str(TESTS / name) for name in EXISTING if (TESTS / name).exists()]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-p", "jcc_lockstep_plugin",
         f"--basetemp={tmp_path / 'inner'}", *files],
        cwd=TESTS.parent, env=env, capture_output=True, text=True, timeout=900,
    )
    assert done.returncode == 0, done.stdout[-6000:] + done.stderr[-3000:]
    ran = json.loads(counts.read_text())
    assert ran["controllers"] > 20 and ran["ticks"] > 2000, ran


# ── 2. fuzz ────────────────────────────────────────────────────────────────────────────────────────────────────────


class Plant:
    """Joints under a board PD with caps, hard stops, a gravity-ish bias, encoder-count noise (seeded)."""

    def __init__(self, names, rng):
        self.names, self.rng = tuple(names), rng
        n = len(self.names)
        self.q = np.array([rng.uniform(-0.3, 0.3) for _ in range(n)])
        self.v = np.zeros(n)
        self.tau = np.zeros(n)
        self.offset = np.zeros(n)
        self.stops = [(-1.0 - rng.random(), 1.0 + rng.random()) for _ in range(n)]
        self.t = 0.0

    def read(self, *, effort=True, faults=None, extra=False):
        names, q = self.names, self.q + self.offset
        noise = np.array([self.rng.choice((0.0, 0.0, 1e-4, -1e-4)) for _ in names])
        kwargs = dict(
            name=names, position=q + noise, velocity=self.v.copy(),
            effort=self.tau.copy() if effort else None, header=Header(stamp=round(self.t, 6)),
            temperature=np.full(len(names), 30.0 + self.t), voltage=np.full(len(names), 24.0),
        )
        if faults is not None:
            kwargs["fault"] = np.asarray(faults, dtype=np.int64)
        return ServoState(**kwargs)

    def step(self, command: ServoCommand, defines, dt):
        for name, value in defines.items():
            i = self.names.index(name)
            self.offset[i] = value - self.q[i]
        for _ in range(4):
            h = dt / 4
            for i, name in enumerate(self.names):
                mode = command.mode_of(name)
                tau = 0.0
                if mode == "brake":
                    tau = -0.5 * self.v[i]
                elif mode == "position":
                    kp = 40.0 if command.stiffness is None or np.isnan(command.stiffness[i]) else command.stiffness[i]
                    kd = 1.5 if command.damping is None or np.isnan(command.damping[i]) else command.damping[i]
                    sp = command.position[i] - self.offset[i]
                    vel = 0.0 if command.velocity is None else command.velocity[i]
                    ff = 0.0 if command.feedforward_effort is None else command.feedforward_effort[i]
                    pd = 0.0 if math.isnan(sp) else kp * (sp - self.q[i]) + kd * (vel - self.v[i])
                    tau = pd + ff
                    cap = command.max_effort[i] if command.max_effort is not None else math.nan
                    cap = 3.0 if math.isnan(cap) else cap
                    tau = max(-cap, min(cap, tau))
                self.tau[i] = tau
                self.v[i] += h * (tau - 0.3 * self.v[i] - 0.2 * math.sin(self.q[i])) / 0.05
                self.q[i] += h * self.v[i]
                low, high = self.stops[i]
                if self.q[i] < low or self.q[i] > high:
                    self.q[i] = min(max(self.q[i], low), high)
                    self.v[i] = 0.0
        self.t += dt


def _trajectory(names, start, rng, duration):
    t = np.linspace(0.0, duration, 11)
    goal = start + np.array([rng.uniform(-0.4, 0.4) for _ in names])
    s = (t / duration)[:, None]
    return JointTrajectory(t=t, joint_names=tuple(names), positions=start[None, :] + (goal - start)[None, :] * s)


def _predicate(rng, names, plant):
    j = rng.choice(names)
    pick = rng.randrange(15)
    if pick == 0:
        return Elapsed(duration=rng.uniform(0.02, 0.6))
    if pick == 1:
        return Reached(joints=tuple(rng.sample(names, rng.randint(1, len(names)))), tolerance=rng.choice((0.002, 0.02, 0.1)),
                       speed=rng.choice((0.01, 0.5)), dwell=rng.choice((0.01, 0.03, 0.1)))
    if pick == 2:
        return Settled(joints=(j,), speed=rng.choice((0.01, 0.3)), dwell=rng.choice((0.03, 0.2)),
                       measure=rng.choice(("velocity", "position")))
    if pick == 3:
        return Stall(joint=j, lead=rng.choice((0.01, 0.06)), speed=rng.choice((0.01, 0.2)), dwell=rng.choice((0.02, 0.2)))
    if pick == 4:
        return EffortStall(joint=j, effort=rng.choice((0.2, 1.0)), speed=rng.choice((0.01, 0.3)), dwell=0.05)
    if pick == 5:
        return InCollision(j, effort=rng.choice((None, 0.5)))
    if pick == 6:
        return TravelEnd(j)
    if pick == 7:
        return FollowEnded(tolerance=rng.choice((0.01, 0.2)))
    if pick == 8:
        return Drift(j, max=rng.choice((0.005, 0.05)))
    if pick == 9:
        return Ringing(j, amplitude=rng.choice((0.001, 0.02)), cycles=rng.randint(1, 3), window=rng.choice((0.2, 1.0)))
    if pick == 10:
        return TrackingError(tuple(rng.sample(names, rng.randint(1, len(names)))), max=rng.choice((0.005, 0.05)),
                             dwell=rng.choice((0.0, 0.05)))
    if pick == 11:
        return Above(j, channel=rng.choice(("temperature", "voltage", "effort")), limit=rng.choice((0.3, 30.2, 25.0)))
    if pick == 12:
        return Below(j, channel=rng.choice(("temperature", "voltage", "effort")), limit=rng.choice((-0.3, 30.5, 23.0)))
    if pick == 13:
        return RelaySwitches(j, n=rng.randint(1, 4))
    return Elapsed(duration=0.0)


def _commands(rng, names, plant, trajectory_box):
    out = []
    for j in rng.sample(names, rng.randint(1, len(names))):
        cap = rng.choice((None, 0.5, 2.0))
        mode = rng.randrange(15)
        gains = dict(stiffness=rng.choice((None, None, 20.0)), damping=rng.choice((None, None, 0.8)))
        if mode == 0:
            out.append(JointCommand.to(j, rng.uniform(-1.2, 1.2), speed=rng.choice((0.3, 1.0, 4.0)), max_effort=cap or 2.0,
                                       feedforward_effort=rng.choice((0.0, 0.1)), **gains))
        elif mode == 1:
            out.append(JointCommand.move_by(j, rng.uniform(-0.5, 0.5), speed=rng.choice((0.5, 2.0)), max_effort=cap or 2.0))
        elif mode == 2:
            out.append(JointCommand.hold(j, max_effort=cap, **gains) if cap else JointCommand(joint=j, mode="hold", **gains))
        elif mode == 3:
            out.append(JointCommand.at_velocity(j, rng.uniform(-1.5, 1.5), max_effort=cap or 2.0))
        elif mode == 4:
            out.append(JointCommand.effort(j, rng.uniform(-1, 1), max_effort=cap))
        elif mode == 5:
            out.append(JointCommand.effort_ramp(j, rng.uniform(-3, 3) or 1.0, rng.uniform(0.2, 1.5)))
        elif mode == 6:
            out.append(JointCommand.excite(j, Excitation(kind=rng.choice(("chirp", "multisine")), amplitude=0.5,
                                                         duration=0.4, band=(1.0, 5.0))))
        elif mode == 7:
            out.append(JointCommand.relay(j, levels=(-0.4, 0.6), hysteresis=rng.choice((0.001, 0.01))))
        elif mode == 8:
            out.append(JointCommand.heat(j, 2.0))
        elif mode == 9:
            out.append(rng.choice((JointCommand.stop, JointCommand.brake, JointCommand.limp))(j))
        elif mode == 10:
            out.append(JointCommand.define(j, rng.uniform(-0.2, 0.2)))
        elif mode in (11, 12):
            group = tuple(n for n in names if rng.random() < 0.6) or (j,)
            if trajectory_box.get("t") is None or rng.random() < 0.5:
                trajectory_box["t"] = _trajectory(names, plant.q + plant.offset, rng, rng.choice((0.2, 0.5)))
            via = None if mode == 11 else "jtc"
            return [JointCommand.follow(n, trajectory_box["t"], max_effort=rng.choice((None, 1.5)), via=via)
                    for n in group]
        else:
            out.append(JointCommand.stop("*") if rng.random() < 0.5 else JointCommand.to(j, 0.0, speed=1.0, max_effort=2.0))
    seen, unique = set(), []
    for command in out:  # one command per joint per Command (ALL_JOINTS alone)
        if command.joint == "*":
            return [command]
        if command.joint not in seen:
            seen.add(command.joint)
            unique.append(command)
    return unique


def _sequence(rng, names, plant, box):
    steps = []
    tags = []
    for k in range(rng.randint(1, 6)):
        kind = rng.randrange(6)
        if kind <= 2:
            try:
                steps.append(Command(tuple(_commands(rng, names, plant, box)), name=f"c{k}"))
            except ValueError:
                steps.append(Delay(0.05, name=f"d{k}"))
        elif kind == 3:
            steps.append(Delay(rng.choice((0.0, 0.03, 0.2)), name=f"d{k}"))
        else:
            until = tuple(_predicate(rng, names, plant) for _ in range(rng.randint(1, 3)))
            fail = ()
            if rng.random() < 0.4:
                fail = (FailWhen(_predicate(rng, names, plant), f"fail{k}"),)
            j = rng.choice(names)
            tag = f"touch:{j}:{k}" if rng.random() < 0.5 else f"tag{k}"
            record = None
            if rng.random() < 0.5:
                record = Record(j, tag, rng.choice(("position", "position", "effort", "velocity")))
                if record.channel == "position":
                    tags.append((j, tag))
            sample = Record(j, f"s{k}", rng.choice(("position", "velocity"))) if rng.random() < 0.2 else None
            steps.append(Condition(until, mode=rng.choice(("all", "any")), fail=fail,
                                   timeout=rng.choice((None, 0.1, 0.5)), record=record, sample=sample, name=f"w{k}"))
            if tags and rng.random() < 0.3:
                jt, tag = rng.choice(tags)
                reduce = Reduce(jt, tag, define=rng.choice((None, 0.1)), tolerance=rng.choice((0.001, 0.5)),
                                verify=rng.random() < 0.3, expected=rng.choice((None, 0.0)))
                steps.append(Command((JointCommand.hold(jt, max_effort=2.0),), reduce=reduce, name=f"r{k}"))
    return JointCommandSequence(name=f"seq{rng.random():.3f}", steps=steps,
                                max_speed=rng.choice((None, 3.0, 0.4)), guard_policy=rng.choice(("log", "abort")))


def _fuzz_run(seed, ticks=300):
    rng = random.Random(seed)
    names = tuple(f"j{i}" for i in range(rng.randint(1, 4)))
    plant = Plant(names, rng)
    kwargs = {}
    if rng.random() < 0.3:
        kwargs["slack"] = {names[0]: "brake"}
    if rng.random() < 0.3:
        kwargs["fault_policy"] = FaultPolicy(on_abort={names[-1]: rng.choice(("hold", "brake"))},
                                             max_speed=rng.choice((None, 2.0)))
    if rng.random() < 0.3:
        class Detector:  # stateless: both sides ask it
            def contact(self, state, command, t):
                return {n: abs(float(state.velocity[i])) < 0.05 for i, n in enumerate(state.name)}
        kwargs["detector"] = Detector()
    jcc = Lockstep(names, **kwargs)
    box: dict = {}
    dt = rng.choice((0.01, 0.004))
    last_follows = ()
    for k in range(ticks):
        r = rng.random()
        if k == 0 or r < 0.06:
            try:
                jcc.submit(_sequence(rng, names, plant, box), client=rng.choice(("a", "b")))
            except (ValueError, TypeError):
                pass
        elif r < 0.07:
            jcc.stop(client="s", joints=rng.choice((None, (rng.choice(names),))))
        elif r < 0.08:
            j = rng.choice(names)
            jcc.send(ServoCommand(name=(j,), position=np.array([rng.uniform(-1, 1)]),
                                  max_effort=rng.choice((None, np.array([1.0]))),
                                  mode=rng.choice((None, ("brake",)))), client="send")
        for request in last_follows:
            if rng.random() < 0.3:
                jcc.follow_status(request.id, rng.choice(("running", "running", "done", "aborted")),
                                  rng.choice(("", "late")))
        board = None
        if rng.random() < 0.03:
            board = {rng.choice(names): rng.choice(("timeout", "fault", "other"))}
        faults = None
        if rng.random() < 0.02:
            faults = [rng.choice((0, 0, 7)) for _ in names]
        state = plant.read(effort=rng.random() > 0.05, faults=faults)
        out = jcc.tick(state, dt, board_mode=board)
        last_follows = out.follows
        plant.step(out.command, out.defines, dt)
    return jcc


@pytest.mark.parametrize("seed", range(60))
def test_fuzz_lockstep(seed):
    _fuzz_run(seed)


# ── 3. the surface ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_cpp_is_available_here():
    assert cpp_available() == ""


def test_same_outside_and_recognized_by_the_manager():
    assert issubclass(JointCommandControllerCpp, JointCommandController)
    public = {n for n in dir(JointCommandController) if not n.startswith("_")}
    assert public <= set(dir(JointCommandControllerCpp))
    manager = ControllerManager(("a",))
    jcc = JointCommandControllerCpp(("a",))
    manager.add("jcc", jcc, joints=("a",))
    goal = manager.send_goal("jcc", JointCommandSequence(steps=[Command((JointCommand.hold("a", max_effort=1.0),))]))
    state = ServoState(name=("a",), position=np.array([0.1]), velocity=np.zeros(1), effort=np.zeros(1))
    tick = manager.tick(state, 0.01)
    assert tick.owner == {"a": "jcc"} and jcc.result(goal).status == "done"


def test_the_language_line_builds_the_twin():
    from robot_msgs.language import Language, problems

    line = Language.of("cpp")
    built = line.build("jcc", JointCommandController, ("a", "b"))
    assert type(built) is JointCommandControllerCpp, line.report()
    assert not [p for p in problems("robot_msgs") if "JointCommandController" in p]


def test_a_bad_sequence_is_refused_the_same():
    jcc = Lockstep(("a",))
    goal = jcc.submit("not a sequence")
    same(jcc._lock_py.result(goal), jcc._lock_cpp.result(goal))
    with pytest.raises(ValueError):
        Lockstep(("a",), slack={"a": "limp"})
