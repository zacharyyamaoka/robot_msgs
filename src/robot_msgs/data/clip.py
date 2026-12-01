"""Clip — what a query returns, everywhere."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import finite, name
from robot_msgs.data.availability import Availability, availability
from robot_msgs.data.event import Event
from robot_msgs.data.time_range import TimeRange
from robot_msgs.geometry.vector3 import expect_type


@dataclass(frozen=True, eq=False, repr=False)
class Clip(Msg):
    """The span `start`..`end` (s) of run `run_id` that a `Query` selected, around `event` (None for a plain window).

    - `availability`: where the span as a whole is (one of `AVAILABILITY`; ``here`` when all of it is readable).
    - `gaps`: the parts that are not here, as ``(TimeRange, availability)`` pairs in time order.

    Messages are never inline: the local loader fetches them for a Clip (data_recorder ``load(clip)``).
    """

    run_id: str
    start: float
    end: float
    event: Event | None = None
    availability: str = Availability.HERE
    gaps: tuple[tuple[TimeRange, str], ...] = ()

    def __post_init__(self) -> None:
        set_field(self, "run_id", name("Clip", "run_id", self.run_id))
        start = finite("Clip", "start", self.start)
        end = finite("Clip", "end", self.end)
        if end < start:
            raise ValueError(f"Clip.end ({end}) must not be before start ({start})")
        set_field(self, "start", start)
        set_field(self, "end", end)
        if self.event is not None:
            expect_type("Clip.event", self.event, Event)
        set_field(self, "availability", availability("Clip.availability", self.availability))
        gaps = []
        for pair in self.gaps:
            span, where = tuple(pair)
            expect_type("Clip.gaps[].range", span, TimeRange)
            gaps.append((span, availability("Clip.gaps[].availability", where)))
        set_field(self, "gaps", tuple(gaps))

    @property
    def range(self) -> TimeRange:
        return TimeRange(self.start, self.end)
