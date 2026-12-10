"""GraspStatus — is the hand holding it? What a grasp monitor publishes every control tick.

GraspExpectation — the prior it checks against: the band of jaw openings the expected item may
hold the jaw at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

_State = Literal["open", "closing", "held", "empty", "lost", "too_wide", "too_narrow", "fault"]
GRASP_STATES: tuple[str, ...] = (
    "open",
    "closing",
    "held",
    "empty",
    "lost",
    "too_wide",
    "too_narrow",
    "fault",
)
GRASP_FAILURES: tuple[str, ...] = ("empty", "lost", "too_wide", "too_narrow", "fault")
# No belief while the close is under way, none to trust in a fault: there `held` is None.
_UNDECIDED = ("closing", "fault")
# WHY a bound at all: openings and gaps are fractions of the claw's span, so anything far outside
# [0, 1] is a units bug (mm or radians passed through), not a reading. A hair below 0 is real (the
# jaw reads past its target) and is kept.
_FRACTION_RANGE = (-0.5, 1.5)


def _fraction(owner: str, name: str, value: float) -> float:
    value = float(value)
    if not (math.isfinite(value) and _FRACTION_RANGE[0] <= value <= _FRACTION_RANGE[1]):
        raise ValueError(
            f"{owner}.{name} is a fraction of the claw's span (about 0..1), got {value!r}"
        )
    return value


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class GraspStatus(Msg):
    """The hand's grasp belief at one instant. Three readings of one belief:

    - `confidence` — the primary output: P(the hand holds the expected item), 0..1. Low when
      the hand is open, empty, has lost the item, or holds something outside the expected band.
    - `held` — a convenience bool: `confidence >= the publisher's held threshold` (0.5 by
      default). ``None`` while undecided (``closing``) or untrustworthy (``fault``). Consumers
      may read it, or apply their own threshold to `confidence`.
    - `state` — the category: ``"open"`` (not grasping), ``"closing"`` (the close is under way,
      no evidence yet), ``"held"``, ``"empty"`` (closed on nothing), ``"lost"`` (held, then
      slipped out or dropped), ``"too_wide"`` (held wider than the expected band: likely a
      double pick, a wrong item or a tilted grasp), ``"too_narrow"`` (narrower than the band but
      not shut: a partial or edge grasp, or the item crushed), ``"fault"`` (the hand itself is
      wrong: an item jammed in it, a homing shift, a gripper fault). A slip lowers `confidence`
      and leaves the state ``"held"``; a borderline reading can be ``"held"`` with `held` False.

    And:

    - `gap_fraction`: how far the jaw stopped short of where it was driven, as a fraction of the
      claw's span (0 = it reached its target). Unitless on purpose: an uncalibrated claw has no
      trustworthy mm, and a fraction reads the same on any gripper.
    - `reason`: why, in the pick loop's failure-bucket words (``"claw/closed on air ..."``,
      ``"claw/dropped in the carry ..."``, ``"grasp/too wide ..."``).
    - `previous_state`: the state of the publisher's previous message (``""`` on its first), so
      a consumer that sees only this message can tell an edge (`changed`, `entered_failure`)
      without memory of its own.
    - `header.stamp`: when the reading behind it was taken (`stamp` reads it).

    WHY its own type (Zach, 2026-12-01, grasp success detection's two layers): a fast monitor
    beside the controllers publishes it every tick, and the carry controller (abort on lost), the
    behaviour tree (re-attempt at once) and the world model all read the same message, whether a
    five-bar's claw gap or a Robotiq's gOBJ produced it. It is an observation, not a command.
    """

    state: _State
    held: bool | None
    confidence: float
    gap_fraction: float
    reason: str = ""
    previous_state: str = ""
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        expect_type("GraspStatus.header", self.header, Header)
        if self.state not in GRASP_STATES:
            raise ValueError(f"GraspStatus.state must be one of {GRASP_STATES}, got {self.state!r}")
        if self.previous_state not in ("", *GRASP_STATES):
            raise ValueError(
                f"GraspStatus.previous_state must be '' or one of {GRASP_STATES}, "
                f"got {self.previous_state!r}"
            )
        if self.held is not None and not isinstance(self.held, bool):
            raise ValueError(f"GraspStatus.held must be True, False or None, got {self.held!r}")
        if (self.held is None) != (self.state in _UNDECIDED):
            raise ValueError(
                f"GraspStatus.held is None exactly in {_UNDECIDED}; state {self.state!r} "
                f"has held={self.held!r}"
            )
        confidence = float(self.confidence)
        if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise ValueError(f"GraspStatus.confidence must be in [0, 1], got {confidence!r}")
        set_field(self, "confidence", confidence)
        set_field(self, "gap_fraction", _fraction("GraspStatus", "gap_fraction", self.gap_fraction))
        set_field(self, "reason", str(self.reason))

    @property
    def stamp(self) -> float:
        """When the reading behind this belief was taken (s): `header.stamp`."""
        return self.header.stamp

    @property
    def decided(self) -> bool:
        """The publisher has a belief to act on (`held` is not None)."""
        return self.held is not None

    @property
    def failed(self) -> bool:
        """A state the pick must react to: empty, lost, too_wide, too_narrow or fault."""
        return self.state in GRASP_FAILURES

    @property
    def changed(self) -> bool:
        """This message's state differs from the publisher's previous one."""
        return self.state != self.previous_state

    @property
    def entered_failure(self) -> bool:
        """The tick a failure began: tell the other controllers now."""
        return self.failed and self.changed


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class GraspExpectation(Msg):
    """The jaw openings the expected item may hold the claw at, as fractions of its span.

    - `width_fraction`: where perception expects the item to hold the jaw (its estimated width
      through the claw's width table).
    - `lower_fraction` / `upper_fraction`: the accepted band. Below it (but not shut) the grasp
      is too narrow: a partial or edge grasp, or the item crushed; above it too wide: a second
      item, a wrong item or a tilted grasp. A compressible item (a chip bag) has its lower bound
      far below its width.
    - `object_id`: what it is for (a detection id or class), ``""`` when unknown.

    WHY a band, not a width (Zach, 2026-12-01): "double pick" was one side of a general check -
    is the item in the jaws the size we expected - and how far each side may stray is the
    item's own property (perception's width error, its compressibility).
    """

    width_fraction: float
    lower_fraction: float
    upper_fraction: float
    object_id: str = ""

    def __post_init__(self) -> None:
        for name in ("width_fraction", "lower_fraction", "upper_fraction"):
            set_field(self, name, _fraction("GraspExpectation", name, getattr(self, name)))
        if not (self.lower_fraction <= self.width_fraction <= self.upper_fraction):
            raise ValueError(
                "GraspExpectation must have lower_fraction <= width_fraction <= upper_fraction, "
                f"got {self.lower_fraction}, {self.width_fraction}, {self.upper_fraction}"
            )
        set_field(self, "object_id", str(self.object_id))

    @classmethod
    def from_width(
        cls, width_fraction: float, *, below: float, above: float, object_id: str = ""
    ) -> GraspExpectation:
        """The band [width - below, width + above]; both tolerances are explicit and >= 0."""
        for name, value in (("below", below), ("above", above)):
            if not (math.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f"GraspExpectation.from_width: {name} must be >= 0, got {value!r}")
        width = float(width_fraction)
        return cls(
            width_fraction=width,
            lower_fraction=width - float(below),
            upper_fraction=width + float(above),
            object_id=object_id,
        )

    def contains(self, opening_fraction: float) -> bool:
        """The jaw opening lies inside the band (bounds included)."""
        return self.lower_fraction <= float(opening_fraction) <= self.upper_fraction
