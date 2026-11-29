"""The three primitive step kinds a `JointCommandController` runs: `Command`, `Delay`, `Condition`.

Zach's Dec 2025 MoteusSeqController design, settled 2026-11-27 as the backend of the joint command API:

- `Command([JointCommand, ...])` sets each named joint's mode and setpoint from now on. It never waits.
- `Delay(seconds)` waits; every joint keeps its last Command.
- `Condition(until, timeout=..., fail=...)` waits until its predicates hold. Not done within `timeout` ends the
  sequence aborted (the reason names the timeout); a `fail` predicate that holds first ends it aborted with
  that predicate's reason ("no contact before max travel").

A `JointCommandSequence` is a list of these, read top to bottom like a recipe. The helper FUNCTIONS in
`robot_msgs.control.helpers` return lists of them (`find_hardstop`, `move_to`, ...), so a recipe needs no
intermediate classes (Zach, 2026-11-27: "I want all of the helpers to be functions ... that return a list of
the primitives").

Two data hooks keep a repeated hard-stop find inside three kinds (ruler v2 of the Joint Command Controller
track found it needs them, so they are first-class): `Condition(record=Record(joint, tag))` records the
joint's measured position when the Condition holds (a touch), and `Command(reduce=Reduce(...))` turns the
recorded touches into a `HardstopReport` (mean, spread) and defines the joint, or refuses and aborts.

Contact is hand-rolled behind ONE call, `InCollision(joint)` = `is_in_collision(joint)` (Zach, 2026-11-27
:1339, "for v1 I prefer to just do hand rolled as we have done so far, while collision detection is
unstable"): the `Stall` lead rule, or `EffortStall` when `effort` is given, or the controller's `detector`.

Every primitive also carries where it came from in the recipe, so a log or a viewer can show the recipe at
the level it was written (Zach, 2026-11-27: "we should support adding meta data to the sequence where you can add
the more semantically meaningful view ... we can kinda look at the lower level but we can also see it at a higher
level"): `label` is the author's own words for a stretch of the recipe (`helpers.step("Home the elbow", ...)`),
`call` the helper call as written (`find_hardstop("elbow", -1, 0.3, 3.0, 1.2, define=-2.356)`, stamped by every
helper), `name` the step name the controller's log and its timeout reasons use. None of the three changes what
the controller does; `helpers.outline(sequence)` reads them back as label > call > primitives.

Units are SI (rad, rad/s, N·m, s); degrees only in text a human reads.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from robot_msgs._core import Msg, set_field
from robot_msgs.control.joint_command import (
    ALL_JOINTS,
    EffortStall,
    Elapsed,
    JointCommand,
    Reached,
    Settled,
    Stall,
)

# WHY 1 mrad: sim2real's repeat_checked_seek refuses a stop that does not repeat within 1 mrad
HARDSTOP_TOLERANCE_RAD = 0.001
# WHY 0.035 rad (2°): the Joint Command Controller spec's "back off (say 2°)"
HARDSTOP_BACKOFF_RAD = 0.035


def _positive(owner: str, name: str, value: float) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{owner}.{name} must be finite and positive, got {value!r}")
    return value


# ── the predicates added in 0.8 (Elapsed, Reached, Settled, Stall, EffortStall are joint_command's) ──────────


@dataclass(frozen=True, eq=False, repr=False)
class InCollision(Msg):
    """`is_in_collision(joint)`: the joint is pressing on something and at rest against it.

    Behind the call (v1, hand-rolled): the controller's `detector` when it has one; else the `Stall` lead
    rule (the setpoint leads by more than 0.06 rad while the joint moves slower than 0.01 rad/s for 0.2 s),
    or the `EffortStall` rule with this `effort` threshold (N·m) when it is set."""

    joint: str
    effort: float | None = None

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        if self.effort is not None:
            set_field(self, "effort", _positive("InCollision", "effort", self.effort))

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class TravelEnd(Msg):
    """`joint`'s ramp reached its target and the joint settled there with no contact: a seek that ran out of
    travel. Meant as a `fail` predicate ("no contact before max travel")."""

    joint: str

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class FollowEnded(Msg):
    """Every trajectory followed so far has played to its end and each of its joints is within `tolerance`
    (rad) of its last point."""

    tolerance: float = math.radians(1.0)

    def __post_init__(self) -> None:
        set_field(self, "tolerance", _positive("FollowEnded", "tolerance", self.tolerance))

    def watched(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, eq=False, repr=False)
class Drift(Msg):
    """The joint moved more than `max` rad or m since this Condition began."""

    joint: str
    max: float
    since: Literal["step"] = "step"

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        set_field(self, "max", _positive("Drift", "max", self.max))
        if self.since != "step":
            raise ValueError("Drift.since must be 'step'")

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class Ringing(Msg):
    """At least `cycles` oscillations about a position reference in `window` seconds.

    Each side of a cycle must exceed `amplitude` (rad or m).
    """

    joint: str
    amplitude: float
    cycles: int
    window: float

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        set_field(self, "amplitude", _positive("Ringing", "amplitude", self.amplitude))
        set_field(self, "window", _positive("Ringing", "window", self.window))
        if (
            isinstance(self.cycles, bool)
            or not math.isfinite(self.cycles)
            or self.cycles < 1
            or self.cycles != int(self.cycles)
        ):
            raise ValueError("Ringing.cycles must be a positive integer")
        set_field(self, "cycles", int(self.cycles))

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class TrackingError(Msg):
    """Any listed joint has exceeded `max` tracking error (rad or m) for `dwell` seconds."""

    joints: tuple[str, ...]
    max: float
    dwell: float

    def __post_init__(self) -> None:
        joints = (self.joints,) if isinstance(self.joints, str) else tuple(map(str, self.joints))
        if not joints or not all(joints) or len(set(joints)) != len(joints):
            raise ValueError("TrackingError.joints must name one or more distinct joints")
        set_field(self, "joints", joints)
        set_field(self, "max", _positive("TrackingError", "max", self.max))
        dwell = float(self.dwell)
        if not (math.isfinite(dwell) and dwell >= 0):
            raise ValueError("TrackingError.dwell must be finite and non-negative")
        set_field(self, "dwell", dwell)

    def watched(self) -> tuple[str, ...]:
        return self.joints


ThresholdChannel = Literal["temperature", "voltage", "effort"]


def _validate_threshold(predicate: Above | Below) -> None:
    owner = type(predicate).__name__
    if predicate.channel not in ("temperature", "voltage", "effort"):
        raise ValueError(f"{owner}.channel must be temperature, voltage or effort")
    limit = float(predicate.limit)
    if not math.isfinite(limit):
        raise ValueError(f"{owner}.limit must be finite")
    set_field(predicate, "joint", str(predicate.joint))
    set_field(predicate, "limit", limit)


@dataclass(frozen=True, eq=False, repr=False)
class Above(Msg):
    """A measured temperature (°C), voltage (V) or signed effort (N·m or N) exceeds a limit."""

    joint: str
    channel: ThresholdChannel
    limit: float

    def __post_init__(self) -> None:
        _validate_threshold(self)

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class Below(Msg):
    """A measured temperature (°C), voltage (V) or signed effort (N·m or N) is below a limit."""

    joint: str
    channel: ThresholdChannel
    limit: float

    def __post_init__(self) -> None:
        _validate_threshold(self)

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


@dataclass(frozen=True, eq=False, repr=False)
class RelaySwitches(Msg):
    """The active relay has crossed its hysteresis band enough to switch efforts `n` times."""

    joint: str
    n: int

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 1:
            raise ValueError("RelaySwitches.n must be a positive integer")

    def watched(self) -> tuple[str, ...]:
        return (self.joint,)


Predicate = (
    Elapsed | Reached | Settled | Stall | EffortStall | InCollision | TravelEnd | FollowEnded
    | Drift | Ringing | TrackingError | Above | Below | RelaySwitches
)
PREDICATES: tuple[type, ...] = (
    Elapsed,
    Reached,
    Settled,
    Stall,
    EffortStall,
    InCollision,
    TravelEnd,
    FollowEnded,
    Drift,
    Ringing,
    TrackingError,
    Above,
    Below,
    RelaySwitches,
)


# ── the two data hooks ─────────────────────────────────────────────────────────────────────────────────────────

RecordChannel = Literal["position", "effort", "velocity"]


@dataclass(frozen=True, eq=False, repr=False)
class Record(Msg):
    """When the Condition holds, record the joint's measured `channel` under `tag`."""

    joint: str
    tag: str
    channel: RecordChannel = "position"

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        set_field(self, "tag", str(self.tag))
        if self.channel not in ("position", "effort", "velocity"):
            raise ValueError(f"Record.channel must be position, effort or velocity, got {self.channel!r}")


@dataclass(frozen=True, eq=False, repr=False)
class Reduce(Msg):
    """At the Command carrying it, before its joint commands: `joint`'s touches recorded under `tag` become a
    `HardstopReport` (every touch, mean, spread = max - min).

    - `define` set: a spread within `tolerance` defines the joint so the MEAN of the touches reads `define`
      (the joint rests at its last touch); a wider spread refuses, and the sequence ends aborted naming it.
    - `verify` (with or without `define`): a spread past `tolerance` refuses; with `expected` set, a mean
      more than `tolerance` from it refuses too (a hard stop that is not where the frame says).
    - `other_tag` set (a MIDPOINT define, two opposite stops): the touches under `tag` and under `other_tag` are the
      two stops; each side's spread must stay within `tolerance`, and `define` makes the MIDPOINT of the two sides'
      means read `define`. `span` (rad, the stops' nominal distance apart) with `span_tolerance` refuses when the
      measured distance differs: one of the two "stops" was something else (a false stop, a cable, the other link).
    - `side` names a single stop's seek polarity (-1 lower, +1 upper), independent of its angle.
    WHY refuse on spread: an average hides a stop that moves, and the spread is what catches it.
    WHY a midpoint (the Homing Agent track's UR5e lane, 2026-11-28): a one-sided touch reads the stop PLUS the press
    compliance (1.04 deg on a UR5e wrist at 12 N.m); touching both stops at the same press puts the same compliance
    on each side with opposite signs, and their midpoint cancels it (10/10 within 0.1 deg vs 0/10 one-sided)."""

    joint: str
    tag: str
    define: float | None = None
    tolerance: float = HARDSTOP_TOLERANCE_RAD
    verify: bool = False
    expected: float | None = None
    other_tag: str | None = None
    span: float | None = None
    span_tolerance: float | None = None
    side: int | None = None

    def __post_init__(self) -> None:
        set_field(self, "joint", str(self.joint))
        set_field(self, "tag", str(self.tag))
        for name in ("define", "expected"):
            value = getattr(self, name)
            if value is not None:
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Reduce.{name} must be finite, got {value!r}")
                set_field(self, name, value)
        set_field(self, "tolerance", _positive("Reduce", "tolerance", self.tolerance))
        set_field(self, "verify", bool(self.verify))
        if self.side is not None:
            if isinstance(self.side, bool) or self.side not in (-1, 1) or self.other_tag is not None:
                raise ValueError("Reduce.side must be -1 or +1 for a single-stop reduction")
            set_field(self, "side", int(self.side))
        if self.other_tag is not None:
            set_field(self, "other_tag", str(self.other_tag))
            if self.other_tag == self.tag:
                raise ValueError("Reduce.other_tag must name the OTHER stop's touches, not tag again")
        if (self.span is None) != (self.span_tolerance is None):
            raise ValueError("Reduce.span and Reduce.span_tolerance go together")
        if self.span is not None:
            if self.other_tag is None:
                raise ValueError("Reduce.span checks the distance between two stops: it needs other_tag")
            set_field(self, "span", _positive("Reduce", "span", self.span))
            set_field(self, "span_tolerance", _positive("Reduce", "span_tolerance", self.span_tolerance))


@dataclass(frozen=True, eq=False, repr=False)
class ZeroCrossing(Msg):
    """At the Command carrying it (as its `reduce`): `joint`'s zero from a two-way sweep under gravity, cross-checked by releases,
    then (with `define` set) a define so that zero reads `define`. The math is `robot_msgs.control.zero_crossing`; the report lands
    in `JointCommandResult.zeros[joint]`.

    - `up`, `down`: the sample tags (`Condition(sample=Record(joint, tag))`) of a slow position-hold sweep up through the zero and
      back down. The zero is where the MEAN of the two torque-vs-angle curves crosses zero: friction, odd in velocity, cancels.
      `trim` (rad) is dropped at each end of each sweep, samples at or over `saturated` (N.m) are dropped, `window` (rad) is the
      half-width of the line fitted through the crossing.
    - `releases`: four Record tags (released above, rest above, released below, rest below), one entry per release; with
      `agree` (rad) set, the releases' zero (a swing model, zero_crossing.release_zero) must agree with the sweep's within it, else
      the sequence ends aborted naming the disagreement. Releases that moved under `min_swing` (rad) did not swing and are dropped.
    WHY a primitive and not a reader beside the sequence (Zach, Daily Note 2026-11-28): a skill returns a JointCommandSequence
    directly, and the sequence itself defines the zero, so the run's result is the homing result."""

    joint: str
    up: str
    down: str
    define: float | None = 0.0
    window: float = math.radians(8.0)
    trim: float = math.radians(3.0)
    saturated: float = math.inf
    releases: tuple[str, ...] = ()
    agree: float | None = None
    min_swing: float = math.radians(1.0)

    def __post_init__(self) -> None:
        for name in ("joint", "up", "down"):
            set_field(self, name, str(getattr(self, name)))
        set_field(self, "releases", tuple(str(t) for t in self.releases))
        if self.releases and len(self.releases) != 4:
            raise ValueError("ZeroCrossing.releases is four tags: released above, rest above, released below, rest below")
        if self.agree is not None and not self.releases:
            raise ValueError("ZeroCrossing.agree needs releases to cross-check against")
        if self.define is not None:
            set_field(self, "define", float(self.define))
            if not math.isfinite(self.define):
                raise ValueError("ZeroCrossing.define must be finite")
        for name in ("window", "min_swing"):
            set_field(self, name, _positive("ZeroCrossing", name, getattr(self, name)))
        set_field(self, "trim", float(self.trim))
        set_field(self, "saturated", float(self.saturated))
        if self.agree is not None:
            set_field(self, "agree", _positive("ZeroCrossing", "agree", self.agree))


@dataclass(frozen=True, eq=False, repr=False)
class FailWhen(Msg):
    """A Condition's failure: when `predicate` holds before the Condition is done, the sequence ends aborted
    with `reason`."""

    predicate: Predicate
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.predicate, PREDICATES):
            raise TypeError(f"FailWhen: {type(self.predicate).__name__} is not a predicate")
        set_field(self, "reason", str(self.reason))


# ── the three primitives ───────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False, repr=False)
class Command(Msg):
    """Set each joint in `commands` (one `JointCommand` per joint) from now on. Never waits.

    `reduce`, if set, runs first (a repeated hard-stop find's last Command). `name` is the recipe step it
    came from (the command log's `step`); `call` the helper call as written and `label` the author's words for
    this stretch of the recipe (see the module docstring), both metadata only."""

    commands: tuple[JointCommand, ...]
    reduce: Reduce | ZeroCrossing | None = None
    name: str = ""
    call: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        commands = tuple(self.commands)
        set_field(self, "commands", commands)
        set_field(self, "name", str(self.name))
        set_field(self, "call", str(self.call))
        set_field(self, "label", str(self.label))
        for command in commands:
            if not isinstance(command, JointCommand):
                raise TypeError(
                    f"Command {self.name!r}: {type(command).__name__} is not a JointCommand"
                )
        joints = [command.joint for command in commands]
        if not joints and self.reduce is None:
            raise ValueError(f"Command {self.name!r} commands no joint")
        if len(joints) != len(set(joints)):
            raise ValueError(f"Command {self.name!r}: one JointCommand per joint, got {joints}")
        if ALL_JOINTS in joints and len(joints) > 1:
            raise ValueError(
                f"Command {self.name!r}: {ALL_JOINTS!r} (every joint) must stand alone"
            )

    @property
    def joints(self) -> tuple[str, ...]:
        return tuple(command.joint for command in self.commands)


@dataclass(frozen=True, eq=False, repr=False)
class Delay(Msg):
    """Wait `seconds`. Every joint keeps its last Command. `call` and `label` are metadata, as on `Command`."""

    seconds: float
    name: str = ""
    call: str = ""
    label: str = ""

    def __post_init__(self) -> None:
        set_field(self, "seconds", float(self.seconds))
        set_field(self, "name", str(self.name))
        set_field(self, "call", str(self.call))
        set_field(self, "label", str(self.label))
        if not (math.isfinite(self.seconds) and self.seconds >= 0.0):
            raise ValueError(f"Delay.seconds must be finite and >= 0, got {self.seconds!r}")


@dataclass(frozen=True, eq=False, repr=False)
class Condition(Msg):
    """Wait until the `until` predicates hold (`mode` `all` or `any`).

    - `fail`: `FailWhen`s (or `(predicate, reason)` pairs); one that holds first ends the sequence aborted.
    - `timeout` (s): not done by then ends it aborted, reason naming the timeout. `None` derives one when
      the Condition starts: 1.5 x (the longest remaining ramp ÷ its speed, a trajectory's rest, an
      `Elapsed`) + 1 s.
    - `record`: one or several readings from the tick when it holds. Position touches can feed `Reduce`.
    - `sample`: every tick it waits (and the tick it holds), record the joint's (position, effort) under the tag: a curve, for
      `ZeroCrossing` (a sweep's torque against angle). A velocity channel also includes velocity in the result.
    - `call`, `label`: metadata, as on `Command`."""

    until: tuple[Predicate, ...]
    mode: Literal["all", "any"] = "all"
    fail: tuple[FailWhen, ...] = ()
    timeout: float | None = None
    record: Record | tuple[Record, ...] | None = None
    name: str = ""
    call: str = ""
    label: str = ""
    sample: Record | None = None

    def __post_init__(self) -> None:
        until = tuple(self.until) if isinstance(self.until, (list, tuple)) else (self.until,)
        set_field(self, "until", until)
        fails = tuple(f if isinstance(f, FailWhen) else FailWhen(f[0], f[1]) for f in self.fail)
        set_field(self, "fail", fails)
        set_field(self, "name", str(self.name))
        set_field(self, "call", str(self.call))
        set_field(self, "label", str(self.label))
        if isinstance(self.record, (list, tuple)):
            # WHY decode here: Msg resolves tagged unions one message at a time. A group arrives as a JSON list.
            records = tuple(
                Record.from_dict(item) if isinstance(item, Mapping) else item for item in self.record
            )
            if any(not isinstance(item, Record) for item in records):
                raise TypeError("Condition.record must contain only Record messages")
            set_field(self, "record", records)
        elif self.record is not None and not isinstance(self.record, Record):
            raise TypeError("Condition.record must be a Record or tuple of Record messages")
        if self.sample is not None and not isinstance(self.sample, Record):
            raise TypeError("Condition.sample must be a Record")
        if not until:
            raise ValueError(f"Condition {self.name!r} waits on no predicate")
        for predicate in until:
            if not isinstance(predicate, PREDICATES):
                raise TypeError(
                    f"Condition {self.name!r}: {type(predicate).__name__} is not a predicate"
                )
        if self.mode not in ("all", "any"):
            raise ValueError(f"Condition.mode is all or any, got {self.mode!r}")
        if self.timeout is not None:
            set_field(self, "timeout", _positive("Condition", "timeout", self.timeout))

    def watched(self) -> tuple[str, ...]:
        """The joints its `until` predicates read."""
        return tuple(joint for predicate in self.until for joint in predicate.watched())


Primitive = Command | Delay | Condition
PRIMITIVES: tuple[type, ...] = (Command, Delay, Condition)
