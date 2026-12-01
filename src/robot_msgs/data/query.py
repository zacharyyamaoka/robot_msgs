"""Query — the ONE way to select run data."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from robot_msgs._core import Msg, set_field
from robot_msgs.data import predicate
from robot_msgs.data._common import finite, integer, name
from robot_msgs.data.event import Event, _labels
from robot_msgs.data.region import Region
from robot_msgs.data.time_range import TimeRange
from robot_msgs.data.window import Window
from robot_msgs.geometry.vector3 import expect_type

FIDELITIES = ("best", "full", "low")
"""``best``: full rate, falling back to the low-rate tier where full rate is gone; ``full`` / ``low``: that tier only."""
INCLUDE = ("streams", "media", "attachments")
"""What of a run to fetch: its MCAP streams, its media/ videos, its attachments/."""


@dataclass(frozen=True, eq=False, repr=False)
class Query(Msg):
    """Which run data you want. Every field narrows; the defaults select everything. A list of queries is a union.

    Run level: `robot`, `deployment`, `kind`, `tags` (all must match), `time` (overlaps the run, or the event).
    Event level: `event` (the event name, `Event.trigger_id`), `where` (a `predicate` condition), `region` (the event's
    values x, y[, z] inside it); each match becomes one Clip spanning the event widened by `pad`.
    What to read: `topics` (empty = all), `fidelity` (`FIDELITIES`), `include` (`INCLUDE`).
    `sample` keeps that fraction of matches by a stable hash of `seed` and the match (`sampled()`), so the same query
    picks the same examples on every machine.

    WHY one type (vault note "Run Data Black Boxes — … the Frozen Outer API", 2026-11-30, §5.1): the dashboard's
    selection, a training set's definition, an upload policy's filter and a download are the same question; it is the
    superset of fleet_pool's Query and data_recorder's query(name, where, pad_s).
    """

    event: str | None = None
    where: str = ""
    pad: Window = field(default_factory=lambda: Window(before_s=0.0, after_s=0.0))
    time: TimeRange | None = None
    robot: str | None = None
    deployment: str | None = None
    kind: str | None = None
    tags: tuple[tuple[str, str], ...] = ()
    region: Region | None = None
    topics: tuple[str, ...] = ()
    fidelity: str = "best"
    sample: float = 1.0
    seed: int = 0
    include: tuple[str, ...] = ("streams",)

    def __post_init__(self) -> None:
        for key in ("event", "robot", "deployment", "kind"):
            value = getattr(self, key)
            if value is not None:
                set_field(self, key, name("Query", key, value))
        set_field(self, "where", predicate.check(self.where))
        expect_type("Query.pad", self.pad, Window)
        if self.time is not None:
            expect_type("Query.time", self.time, TimeRange)
        if self.region is not None:
            expect_type("Query.region", self.region, Region)
        set_field(self, "tags", _labels(self.tags))
        if isinstance(self.topics, str):
            raise TypeError("Query.topics is a tuple of topic names, got a bare string")
        set_field(self, "topics", tuple(name("Query", "topics", t) for t in self.topics))
        if self.fidelity not in FIDELITIES:
            raise ValueError(f"Query.fidelity must be one of {FIDELITIES}, got {self.fidelity!r}")
        sample = finite("Query", "sample", self.sample)
        if not 0.0 <= sample <= 1.0:
            raise ValueError(f"Query.sample must be in [0, 1], got {sample}")
        set_field(self, "sample", sample)
        set_field(self, "seed", integer("Query", "seed", self.seed))
        include = tuple(self.include) if not isinstance(self.include, str) else (self.include,)
        unknown = sorted(set(include) - set(INCLUDE))
        if unknown or not include:
            raise ValueError(f"Query.include: {unknown or 'empty'}; choose from {INCLUDE}")
        set_field(self, "include", include)

    # ── evaluation: pure, the same in every box ──────────────────────────────

    def matches(self, run: Mapping[str, Any], event: Event | Mapping[str, Any] | None = None) -> bool:
        """Does this query select `run` (a run.json manifest) — and, when given, its `event`?

        Without an event only the run-level fields decide (could this run hold matches?); with one, everything does.
        Sampling is separate (`sampled()`), because the caller knows what one match is.
        """
        if self.robot is not None and run.get("robot") != self.robot:
            return False
        if self.deployment is not None and run.get("deployment") != self.deployment:
            return False
        if self.kind is not None and run.get("kind") != self.kind:
            return False
        tags = run.get("tags") or {}
        if any(tags.get(k) != v for k, v in self.tags):
            return False
        compiled = predicate.compile(self.where)
        if event is None:
            if self.time is not None and not self.time.overlaps(_run_range(run)):
                return False
            return compiled.uses_events or compiled(predicate.scope(run))
        scope = predicate.scope(run, event)
        if self.event is not None and scope["event"] != self.event:
            return False
        if self.time is not None and not self.time.overlaps(self.span(event, padded=False)):
            return False
        if self.region is not None:
            values = scope["values"]
            point = [values.get(axis) for axis in ("x", "y", "z") if values.get(axis) is not None]
            if len(point) < 2 or not self.region.contains(point):
                return False
        return compiled(scope)

    def span(self, event: Event | Mapping[str, Any], *, padded: bool = True) -> TimeRange:
        """The span this query reads around `event`: its start..end widened by `pad`."""
        start, end = (event["start"], event["end"]) if isinstance(event, Mapping) else (event.start, event.end)
        if not padded:
            return TimeRange(start, end)
        return TimeRange(*self.pad.around(start, end))

    def sampled(self, key: str) -> bool:
        """Keep the match named `key` (e.g. ``f"{run_id}:{event.start!r}"``)? Stable: sha256 of `seed` and `key`."""
        if self.sample >= 1.0:
            return True
        digest = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2.0**64 < self.sample


def _run_range(run: Mapping[str, Any]) -> TimeRange:
    """A run's span from run.json's started_utc / ended_utc (an open run runs to infinity)."""
    start = _epoch(run.get("started_utc"), float("-inf"))
    end = _epoch(run.get("ended_utc"), float("inf"))
    return _Span(start, end)


class _Span:
    def __init__(self, start: float, end: float) -> None:
        self.start, self.end = start, end


def _epoch(text: Any, default: float) -> float:
    if not text:
        return default
    return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
