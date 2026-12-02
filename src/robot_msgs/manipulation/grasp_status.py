"""GraspStatus — is the hand holding it? What a grasp monitor publishes every control tick."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std import Header

_State = Literal["open", "closing", "held", "empty", "lost", "double", "fault"]
GRASP_STATES: tuple[str, ...] = ("open", "closing", "held", "empty", "lost", "double", "fault")
# What `held` must be in each state: True = something is in the jaws, False = nothing,
# None = not decided.
_HELD_FOR = {
    "open": None,
    "closing": None,
    "held": True,
    "double": True,
    "empty": False,
    "lost": False,
    "fault": None,
}
_FAILED = ("empty", "lost", "double", "fault")
# WHY a bound at all: the gap is a fraction of the claw's span, so anything far outside [0, 1] is
# a units bug (mm or radians passed through), not a reading. A hair below 0 is real (the jaw reads
# past its target) and is kept.
_GAP_RANGE = (-0.5, 1.5)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class GraspStatus(Msg):
    """The hand's grasp belief at one instant: a verdict, a confidence and a reason, never a bool.

    - `state`: ``"open"`` (not grasping), ``"closing"`` (the close is under way or not yet settled),
      ``"held"``, ``"empty"`` (closed on nothing), ``"lost"`` (held, then slipped out or dropped),
      ``"double"`` (two items in the jaws: wider than the item's expected width), ``"fault"`` (the
      hand itself is wrong: an item jammed in it, a homing shift, a gripper fault).
    - `held`: something is in the jaws (``True`` for held and double, ``False`` for empty and lost),
      ``None`` while undecided (open, closing) or untrustworthy (fault). Checked against `state`.
    - `confidence`: how sure the monitor is of `state`, 0..1.
    - `gap_fraction`: how far the jaw stopped short of where it was driven, as a fraction of the
      claw's span (0 = it reached its target). Unitless on purpose: an uncalibrated claw has no
      trustworthy mm, and a fraction reads the same on any gripper.
    - `reason`: why, in the pick loop's failure-bucket words (``"claw/closed on air ..."``,
      ``"claw/dropped in the carry ..."``, ``"grasp/double pick ..."``), so a failure is filed as it
      is published.
    - `header.stamp`: when the reading behind it was taken (`stamp` reads it).

    WHY its own type (Zach, 2026-12-01, grasp success detection's two layers): a fast monitor beside
    the controllers publishes it every tick, and the carry controller (abort / hold on lost), the
    behaviour tree (re-attempt at once) and the world model all read the same message, whether a
    five-bar's claw gap or a Robotiq's gOBJ produced it. It is an observation, not a command.
    """

    state: _State
    held: bool | None
    confidence: float
    gap_fraction: float
    reason: str = ""
    header: Header = field(default_factory=Header)

    def __post_init__(self) -> None:
        expect_type("GraspStatus.header", self.header, Header)
        if self.state not in GRASP_STATES:
            raise ValueError(f"GraspStatus.state must be one of {GRASP_STATES}, got {self.state!r}")
        if self.held is not None and not isinstance(self.held, bool):
            raise ValueError(f"GraspStatus.held must be True, False or None, got {self.held!r}")
        if self.held is not _HELD_FOR[self.state]:
            raise ValueError(
                f"GraspStatus.held must be {_HELD_FOR[self.state]} when state is "
                f"{self.state!r}, got {self.held!r}"
            )
        confidence = float(self.confidence)
        if not (math.isfinite(confidence) and 0.0 <= confidence <= 1.0):
            raise ValueError(f"GraspStatus.confidence must be in [0, 1], got {confidence!r}")
        set_field(self, "confidence", confidence)
        gap = float(self.gap_fraction)
        if not (math.isfinite(gap) and _GAP_RANGE[0] <= gap <= _GAP_RANGE[1]):
            raise ValueError(
                "GraspStatus.gap_fraction is a fraction of the claw's span (about 0..1), "
                f"got {gap!r}"
            )
        set_field(self, "gap_fraction", gap)
        set_field(self, "reason", str(self.reason))

    @property
    def stamp(self) -> float:
        """When the reading behind this verdict was taken (s): `header.stamp`."""
        return self.header.stamp

    @property
    def decided(self) -> bool:
        """The monitor has a verdict on whether something is in the jaws."""
        return self.held is not None

    @property
    def failed(self) -> bool:
        """A state the pick must react to: empty, lost, double or fault."""
        return self.state in _FAILED
