"""RecordingRef — where a kept span lives, never the bytes."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import finite, name


@dataclass(frozen=True, eq=False, repr=False)
class RecordingRef(Msg):
    """The span from `start` to `end` (s) under `key` in the store `store`.

    A reference, never the data inline. WHY (vault note "The Outside View", 2026-11-30): an
    upload that carries camera frames inline breaks the moment real cameras flow through it;
    messages pass this instead and the store holds the bytes (an MCAP file, a ReductStore entry
    and time range, an S3 object).
    """

    store: str
    key: str
    start: float
    end: float

    def __post_init__(self) -> None:
        set_field(self, "store", name("RecordingRef", "store", self.store))
        set_field(self, "key", name("RecordingRef", "key", self.key))
        start = finite("RecordingRef", "start", self.start)
        end = finite("RecordingRef", "end", self.end)
        if end < start:
            raise ValueError(f"RecordingRef.end ({end}) must not be before start ({start})")
        set_field(self, "start", start)
        set_field(self, "end", end)

    @property
    def duration_s(self) -> float:
        """How long the span is (s)."""
        return self.end - self.start
