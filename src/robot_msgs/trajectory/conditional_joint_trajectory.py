"""ConditionalJointTrajectory — a plain `JointTrajectory` plus path-time triggers and
decision-point branches, as data.

The plain `JointTrajectory` stays the simplest thing a controller runs; this message lives on top
of it (Zach, Dec 1 2026: "still support the simplest basic one as we have now. this is something
that can live ontop of that ... from the new output type we can create a simplified
JointTrajectory from it"):

- `trajectory` is the nominal path, what runs when no branch is taken; `nominal()` returns it.
- a `TrajectoryTrigger` is an event at a time on that path (``clear_view``, ``release``).
- a `TrajectoryBranch` is a decision point: at `at_s` the controller checks its
  `SignalCondition` (``gripper_width_m < 0.004``: the hand closed on nothing) and, if it holds,
  switches to `then`, which starts at the owner's state at `at_s` and may carry its own triggers
  and branches.
- `flatten(taken)` turns one branch outcome back into a plain `JointTrajectory`, so the basic JTC
  can run any branch choice open-loop.

WHY guards are data, never callables: the plan has to cross a process boundary (like_keras over
dora) and be evaluated by a controller in another language (a C++ JTC later); a lambda can do
neither.

Times: every `at_s` is on its owner's clock, whose 0 is the owner trajectory's first sample
(`t[0]`), as `robot_controllers`' branching JTC counts it. Prior art: KUKA ``TRIGGER WHEN PATH``
and ABB ``TriggIO`` (events on a path), UR "Move until" (a guarded move).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from robot_msgs._core import FrozenDict, Msg, set_field, time_tolerance
from robot_msgs.std import Header
from robot_msgs.std.header import default_header
from robot_msgs.trajectory.joint_trajectory import JointTrajectory
from robot_msgs.trajectory.trajectory import concatenate

ComparisonOp = Literal["<", "<=", ">", ">="]

_COMPARISONS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _at_s(owner: str, value: float) -> float:
    at_s = float(value)
    if not (math.isfinite(at_s) and at_s >= 0.0):
        raise ValueError(f"{owner}.at_s must be finite and >= 0 s, got {value!r}")
    return at_s


@dataclass(frozen=True, eq=False, repr=False)
class TrajectoryTrigger(Msg):
    """An event the controller emits when its owner's clock crosses `at_s` (the camera's
    ``clear_view``, the ``release`` decision). `payload` travels with the event."""

    at_s: float
    name: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        set_field(self, "at_s", _at_s("TrajectoryTrigger", self.at_s))
        set_field(self, "name", str(self.name))
        payload = FrozenDict({str(key): value for key, value in dict(self.payload).items()})
        set_field(self, "payload", payload)


@dataclass(frozen=True, eq=False, repr=False)
class SignalCondition(Msg):
    """A guard as data: ``signals[signal] <op> threshold``, e.g. ``gripper_width_m < 0.004`` (the
    hand closed on nothing). A missing or NaN signal never holds."""

    signal: str
    op: ComparisonOp
    threshold: float

    def __post_init__(self) -> None:
        if self.op not in _COMPARISONS:
            raise ValueError(
                f"SignalCondition.op must be one of {tuple(_COMPARISONS)}, got {self.op!r}"
            )
        set_field(self, "signal", str(self.signal))
        set_field(self, "threshold", float(self.threshold))

    def holds(self, signals: Mapping[str, float]) -> bool:
        """True when the signal is present and compares true against the threshold.

        WHY a missing signal is False: a decision point switches only on evidence, so a dropped
        reading keeps the nominal path rather than taking a branch nobody saw a reason for.
        """
        if self.signal not in signals:
            return False
        value = float(signals[self.signal])
        return bool(_COMPARISONS[self.op](value, self.threshold))


@dataclass(frozen=True, eq=False, repr=False)
class TrajectoryBranch(Msg):
    """A decision point: at `at_s` on the owner's clock, if `condition` holds, switch to `then`.

    `then` starts at the owner's state at `at_s` (its own t[0] maps to that instant) and may carry
    its own triggers and nested branches on its own clock.
    """

    name: str
    at_s: float
    condition: SignalCondition
    then: ConditionalJointTrajectory

    def __post_init__(self) -> None:
        set_field(self, "name", str(self.name))
        set_field(self, "at_s", _at_s(f"TrajectoryBranch {self.name!r}", self.at_s))
        if not isinstance(self.condition, SignalCondition):
            raise TypeError(
                "TrajectoryBranch.condition must be a SignalCondition (data, not a callable), "
                f"got {type(self.condition).__name__}"
            )
        if not isinstance(self.then, ConditionalJointTrajectory):
            raise TypeError(
                "TrajectoryBranch.then must be a ConditionalJointTrajectory "
                "(wrap a plain one with ConditionalJointTrajectory.plain)"
            )


@dataclass(frozen=True, eq=False, repr=False)
class ConditionalJointTrajectory(Msg):
    """A plain `JointTrajectory` (the nominal path) plus triggers and branches, as one message.

    `nominal()` is the plain path; `flatten(taken)` is the plain path for one branch outcome.
    Either runs on the basic `JointTrajectoryController`; the branching JTC runs the whole message
    and decides itself.
    """

    trajectory: JointTrajectory
    triggers: tuple[TrajectoryTrigger, ...] = ()
    branches: tuple[TrajectoryBranch, ...] = ()
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, JointTrajectory):
            raise TypeError(
                "ConditionalJointTrajectory.trajectory must be a JointTrajectory, "
                f"got {type(self.trajectory).__name__}"
            )
        triggers = tuple(self.triggers)
        branches = tuple(self.branches)
        for trigger in triggers:
            if not isinstance(trigger, TrajectoryTrigger):
                raise TypeError(
                    f"triggers holds a {type(trigger).__name__}, not a TrajectoryTrigger"
                )
        for branch in branches:
            if not isinstance(branch, TrajectoryBranch):
                raise TypeError(f"branches holds a {type(branch).__name__}, not a TrajectoryBranch")
        set_field(self, "triggers", triggers)
        set_field(self, "branches", branches)

    @classmethod
    def plain(cls, trajectory: JointTrajectory) -> ConditionalJointTrajectory:
        """`trajectory` with no triggers and no branches: runs exactly as the plain trajectory."""
        return cls(trajectory=trajectory)

    def nominal(self) -> JointTrajectory:
        """The plain path, `trajectory` itself: what runs when no branch is taken."""
        return self.trajectory

    def branch_names(self) -> tuple[str, ...]:
        """Every branch name in the tree, depth-first (a branch, then the branches inside it)."""
        return tuple(self._walk_names())

    def _walk_names(self) -> Iterator[str]:
        for branch in self.branches:
            yield branch.name
            yield from branch.then._walk_names()

    def flatten(self, taken: Iterable[str] = ()) -> JointTrajectory:
        """The plain trajectory for one branch outcome, on the nominal's clock and header.

        `taken` names the branches whose condition holds. At each level the earliest such decision
        point switches (ties in tuple order) and the owner's later branches are never reached,
        exactly as the branching JTC runs them; so naming a branch whose owner was not taken
        changes nothing. The result is the nominal's samples before `at_s`, then the branch's own
        flatten with its t[0] moved to `at_s`. Unknown names raise ValueError.

        WHY: a basic JTC can then run any branch choice open-loop, and the result is the reference
        the branching JTC must match tick for tick.
        """
        names = (taken,) if isinstance(taken, str) else tuple(taken)
        unknown = sorted(set(names) - set(self.branch_names()))
        if unknown:
            listed = ", ".join(map(repr, unknown))
            raise ValueError(f"no branch named {listed}; branches are {self.branch_names()}")
        return self._flatten(frozenset(names))

    def _flatten(self, taken: frozenset[str]) -> JointTrajectory:
        by_time = sorted(self.branches, key=lambda branch: branch.at_s)
        chosen = next((branch for branch in by_time if branch.name in taken), None)
        if chosen is None:
            return self.trajectory
        owner = self.trajectory
        if len(owner) == 0:
            raise ValueError("cannot flatten an empty trajectory")
        self._check_in_range(chosen.at_s, f"branch {chosen.name!r}")
        switch_t = float(owner.t[0]) + chosen.at_s
        tail = chosen.then._flatten(taken)
        if len(tail) == 0:
            raise ValueError(f"branch {chosen.name!r} has an empty trajectory")
        # WHY the owner's header: the branch's clock is tied to its owner by at_s alone; its own
        # stamp says nothing about when it runs.
        tail = tail.replace(t=tail.t - tail.t[0] + switch_t, header=owner.header)
        before = int(np.searchsorted(owner.t, switch_t - time_tolerance(switch_t), side="left"))
        if before == 0:
            return tail
        return concatenate([owner[:before], tail])

    def validate(self, *, tol_rad: float = 2e-3) -> ConditionalJointTrajectory:
        """Raise ValueError unless every trigger and branch lies on its owner's path
        (0 <= at_s <= its duration) and every branch, at any depth, moves its owner's joints and
        starts within `tol_rad` of the owner's position at `at_s` (linear between samples).
        Returns self."""
        owner = self.trajectory
        for trigger in self.triggers:
            self._check_in_range(trigger.at_s, f"trigger {trigger.name!r}")
        for branch in self.branches:
            what = f"branch {branch.name!r}"
            self._check_in_range(branch.at_s, what)
            start = branch.then.trajectory
            if start.joint_names != owner.joint_names:
                raise ValueError(
                    f"{what} moves joints {start.joint_names}, its owner {owner.joint_names}"
                )
            if len(start) == 0:
                raise ValueError(f"{what} has an empty trajectory")
            switch_t = float(owner.t[0]) + branch.at_s
            expected = owner.at(switch_t, extrapolate="clamp").positions
            error = np.abs(start.positions[0] - expected)
            worst = int(np.argmax(error))
            if error[worst] > tol_rad:
                raise ValueError(
                    f"{what} starts {error[worst]:.4g} rad off its owner's "
                    f"{owner.joint_names[worst]} at {branch.at_s} s (tolerance {tol_rad:g} rad)"
                )
            try:
                branch.then.validate(tol_rad=tol_rad)
            except ValueError as inside:
                raise ValueError(f"inside {what}: {inside}") from None
        return self

    def _check_in_range(self, at_s: float, what: str) -> None:
        duration = self.trajectory.duration if len(self.trajectory) else 0.0
        if at_s > duration + time_tolerance(duration):
            raise ValueError(f"{what} at {at_s} s is past the end of its owner ({duration:.6g} s)")
