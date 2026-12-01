"""Conveyor moves and trigger steps for a `HwCommandSequence` (PEP 0002).

A calibration skill stays a pure static description that mixes belt motion, captures and waits;
`run_hw_sequence` plays it:

    HwStep("belt", ConveyorCommand.run(0.04)),                         # start the belt, return at once
    HwStep("cam_a_board", WaitFor(                                     # block until a detector fires
        (SignalCondition("cam_a_board/corner_fraction", ">=", 0.9),
         SignalCondition("cam_a_board/centre_offset_m", "<=", 0.005)),
        timeout_s=20.0, name="board_in_cam_a",
        fail_when=(SignalDelta("belt/position_m", 0.6),))),           # ...or abort after 0.6 m of belt
    HwStep("belt", ConveyorCommand.stop()),
    HwStep("cam_a", Capture("cam_a/fwd/0")),
    HwStep("sweep", Emit("cam_a_done")),                               # a named trigger others can wait on

WHY triggers are named signals, not an ArUco step (Zach, 2026-12-01): "you almost need to monitor the camera sensor as a
software trigger for when it detects an ArUco marker ... We can have commands that are like wait for trigger ... keep the
skill simpler: it outputs the static description and our more general hwCommandController executes it ... It seems a lot
of our controllers basically need to be able to receive and send triggers." So any device publishes named float signals
(`signals() -> {name: float}`, addressed as ``"<device>/<name>"``): a detector over a camera stream (corner fraction, centre
offset), a belt encoder (position), a hardware trigger counter. A wait is a guard on those signals as data
(`SignalCondition`, the same guard `ConditionalJointTrajectory` branches on, plus `SignalDelta` for "moved by"); the
detector itself is a pluggable predicate bound at run time (`Detector`), like a camera is.

WHY guards are data: the plan crosses a process boundary (like_keras over dora) and may be run by another executor.

Prior art: PLC wait-for-input / timer-guarded steps (IEC 61131-3 SFC transitions), UR "Wait for DI" and "Move until",
the first conveyor calibration (bam_brain af5b42d, 2024-12-06): belt at speed until the ChArUco corner fraction rises
above 90 %, then until it falls below 50 %, stop, reverse, 10 s per leg.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from robot_msgs._core import Msg, set_field
from robot_msgs.behavior.bt_state import _frozen_json
from robot_msgs.trajectory.conditional_joint_trajectory import SignalCondition

ConveyorMode = Literal["run", "move_by", "move_to", "stop"]


def _finite(owner: str, name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{owner}.{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True, eq=False, repr=False)
class ConveyorCommand(Msg):
    """One belt command in SI on the belt surface: m, m/s.

    - ``run``: drive at signed `velocity` (m/s, + = the belt's forward) and return at once; the belt keeps
      moving through later steps (a `WaitFor`, a capture) until a ``stop`` or another command.
    - ``move_by``: move signed `distance` (m) at up to `speed` (m/s) and block until there.
    - ``move_to``: move to belt `position` (m, the belt's own encoder frame) at up to `speed` and block.
    - ``stop``: stop and block until stopped.
    Build with the constructors (`run`, `move_by`, `move_to`, `stop`).
    """

    mode: ConveyorMode
    velocity: float | None = None
    distance: float | None = None
    position: float | None = None
    speed: float | None = None

    def __post_init__(self) -> None:
        needs = {"run": ("velocity",), "move_by": ("distance", "speed"), "move_to": ("position", "speed"), "stop": ()}
        if self.mode not in needs:
            raise ValueError(f"ConveyorCommand.mode must be one of {tuple(needs)}, got {self.mode!r}")
        for name in ("velocity", "distance", "position", "speed"):
            value = getattr(self, name)
            if name in needs[self.mode]:
                if value is None:
                    raise ValueError(f"ConveyorCommand {self.mode} needs {name}")
                set_field(self, name, _finite("ConveyorCommand", name, value))
            elif value is not None:
                raise ValueError(f"ConveyorCommand {self.mode} does not take {name}")
        if self.speed is not None and self.speed <= 0.0:
            raise ValueError("ConveyorCommand.speed must be positive")

    @classmethod
    def run(cls, velocity: float) -> ConveyorCommand:
        return cls("run", velocity=velocity)

    @classmethod
    def move_by(cls, distance: float, speed: float) -> ConveyorCommand:
        return cls("move_by", distance=distance, speed=speed)

    @classmethod
    def move_to(cls, position: float, speed: float) -> ConveyorCommand:
        return cls("move_to", position=position, speed=speed)

    @classmethod
    def stop(cls) -> ConveyorCommand:
        return cls("stop")


@dataclass(frozen=True, eq=False, repr=False)
class SignalDelta(Msg):
    """Holds once ``|signals[signal] - its value when the wait began| >= at_least`` (an encoder distance, a count of
    trigger pulses). A signal missing at the start or now never holds."""

    signal: str
    at_least: float

    def __post_init__(self) -> None:
        set_field(self, "signal", str(self.signal))
        at_least = _finite("SignalDelta", "at_least", self.at_least)
        if at_least < 0.0:
            raise ValueError("SignalDelta.at_least must be >= 0")
        set_field(self, "at_least", at_least)

    def holds(self, signals: Mapping[str, float], start: Mapping[str, float]) -> bool:
        if self.signal not in signals or self.signal not in start:
            return False
        delta = abs(float(signals[self.signal]) - float(start[self.signal]))
        return math.isfinite(delta) and delta >= self.at_least


SignalGuard = SignalCondition | SignalDelta
_GUARDS = (SignalCondition, SignalDelta)


def guard_holds(guard: SignalGuard, signals: Mapping[str, float], start: Mapping[str, float]) -> bool:
    """Evaluate one guard; a NaN signal never holds (a dropped detection is not evidence)."""
    if isinstance(guard, SignalDelta):
        return guard.holds(signals, start)
    value = signals.get(guard.signal)
    if value is None or not math.isfinite(float(value)):
        return False
    return guard.holds(signals)


def _guards(owner: str, value: Any) -> tuple[SignalGuard, ...]:
    guards = (value,) if isinstance(value, _GUARDS) else tuple(value)
    for guard in guards:
        if not isinstance(guard, _GUARDS):
            raise TypeError(f"{owner} takes SignalCondition / SignalDelta, got {type(guard).__name__}")
        if "/" not in guard.signal:
            raise ValueError(f"{owner}: signal {guard.signal!r} must be '<device>/<name>'")
    return guards


@dataclass(frozen=True, eq=False, repr=False)
class WaitFor(Msg):
    """Block until the guards in `until` hold (all, or any with ``mode="any"``), polling every `poll_s`.

    Fires as the named trigger `name` (recorded with the signals that made it fire). It ends as a failure when
    `timeout_s` passes first, or when any guard in `fail_when` holds (a travel budget, a fault flag); with
    ``on_timeout="continue"`` a timeout is recorded and the plan goes on.
    """

    until: tuple[SignalGuard, ...]
    timeout_s: float
    mode: Literal["all", "any"] = "all"
    name: str = ""
    fail_when: tuple[SignalGuard, ...] = ()
    on_timeout: Literal["abort", "continue"] = "abort"
    poll_s: float = 0.02

    def __post_init__(self) -> None:
        until = _guards("WaitFor.until", self.until)
        if not until:
            raise ValueError("WaitFor.until needs at least one guard")
        set_field(self, "until", until)
        set_field(self, "fail_when", _guards("WaitFor.fail_when", self.fail_when))
        if self.mode not in ("all", "any"):
            raise ValueError("WaitFor.mode must be 'all' or 'any'")
        if self.on_timeout not in ("abort", "continue"):
            raise ValueError("WaitFor.on_timeout must be 'abort' or 'continue'")
        for name in ("timeout_s", "poll_s"):
            value = _finite("WaitFor", name, getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"WaitFor.{name} must be positive")
            set_field(self, name, value)
        set_field(self, "name", str(self.name))

    @property
    def signals(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(guard.signal for guard in (*self.until, *self.fail_when)))

    def satisfied(self, signals: Mapping[str, float], start: Mapping[str, float]) -> bool:
        results = (guard_holds(guard, signals, start) for guard in self.until)
        return all(results) if self.mode == "all" else any(results)

    def failed(self, signals: Mapping[str, float], start: Mapping[str, float]) -> SignalGuard | None:
        return next((guard for guard in self.fail_when if guard_holds(guard, signals, start)), None)


@dataclass(frozen=True, eq=False, repr=False)
class Emit(Msg):
    """Raise the named trigger `name` on a ``trigger`` device: recorded, counted as the signal
    ``"<device>/<name>"`` for later waits, and passed to the bound device's ``emit(name, payload)`` if it has one."""

    name: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or "/" in self.name:
            raise ValueError("Emit.name must be a non-empty string without '/'")
        set_field(self, "payload", _frozen_json(dict(self.payload), "Emit.payload"))


class Detector:
    """A pluggable predicate on a sensor stream, bound as a ``sensor`` device: each `signals()` grabs one frame from
    `source` (anything with ``capture()``) and returns ``detect(frame)``, a mapping of named floats such as
    ``{"corner_fraction": 0.93, "centre_offset_m": 0.002}``. Runtime glue, not a message: the plan only names the
    signals and their thresholds."""

    def __init__(self, source: Any, detect: Callable[[Any], Mapping[str, float]]):
        self.source = source
        self.detect = detect
        self.last: Mapping[str, float] = {}

    def signals(self) -> Mapping[str, float]:
        self.last = {str(key): float(value) for key, value in dict(self.detect(self.source.capture())).items()}
        return self.last


__all__ = [
    "ConveyorCommand", "ConveyorMode", "Detector", "Emit", "SignalCondition", "SignalDelta", "SignalGuard",
    "WaitFor", "guard_holds",
]
