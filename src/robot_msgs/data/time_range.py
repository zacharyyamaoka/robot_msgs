"""TimeRange — a closed span of time."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import finite


@dataclass(frozen=True, eq=False, repr=False)
class TimeRange(Msg):
    """From `start` to `end` inclusive (s; epoch on the fleet clock, or the producer's clock inside one run)."""

    start: float
    end: float

    def __post_init__(self) -> None:
        start = finite("TimeRange", "start", self.start)
        end = finite("TimeRange", "end", self.end)
        if end < start:
            raise ValueError(f"TimeRange.end ({end}) must not be before start ({start})")
        set_field(self, "start", start)
        set_field(self, "end", end)

    @property
    def duration_s(self) -> float:
        return self.end - self.start

    def contains(self, t: float) -> bool:
        return self.start <= t <= self.end

    def overlaps(self, other: TimeRange) -> bool:
        """True when the two share at least one instant (touching ends count)."""
        return self.start <= other.end and other.start <= self.end
