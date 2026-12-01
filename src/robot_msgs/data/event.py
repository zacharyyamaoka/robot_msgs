"""Event — a span of time a trigger flagged."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import finite, name


@dataclass(frozen=True, eq=False, repr=False)
class Event(Msg):
    """Trigger `trigger_id` held from `start` to `end` (s on the robot's clock; epoch for the
    daily budget), with `labels` as ``(key, value)`` string pairs and `values` as ``(key, number)`` pairs.

    Roboto's Events and ReductStore's labels: what replication filters and dataset queries
    select on. A mapping is accepted for `labels` and kept as its pairs, in order.
    """

    trigger_id: str
    start: float
    end: float
    labels: tuple[tuple[str, str], ...] = ()
    values: tuple[tuple[str, float], ...] = ()
    """Numbers stay numbers (force_n, x, y). Added 2026-11-30 (PEP 0001), additive: default empty, so every Event
    and every dict written before it means the same."""

    def __post_init__(self) -> None:
        set_field(self, "trigger_id", name("Event", "trigger_id", self.trigger_id))
        start = finite("Event", "start", self.start)
        end = finite("Event", "end", self.end)
        if end < start:
            raise ValueError(f"Event.end ({end}) must not be before Event.start ({start})")
        set_field(self, "start", start)
        set_field(self, "end", end)
        set_field(self, "labels", _labels(self.labels))
        set_field(self, "values", _values(self.values))


def _labels(value: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(value, Mapping):
        value = tuple(value.items())
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise TypeError(f"Event.labels must be (key, value) pairs or a mapping, got {value!r}")
    pairs = []
    for pair in value:
        pair = tuple(pair)
        if len(pair) != 2:
            raise ValueError(f"Event.labels holds {pair!r}, not a (key, value) pair")
        pairs.append((str(pair[0]), str(pair[1])))
    return tuple(pairs)


def _values(value: Any) -> tuple[tuple[str, float], ...]:
    if isinstance(value, Mapping):
        value = tuple(value.items())
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise TypeError(f"Event.values must be (key, number) pairs or a mapping, got {value!r}")
    pairs = []
    for pair in value:
        pair = tuple(pair)
        if len(pair) != 2:
            raise ValueError(f"Event.values holds {pair!r}, not a (key, number) pair")
        if isinstance(pair[1], (str, bytes, bool)):
            raise TypeError(f"Event.values[{pair[0]!r}] must be a number, got {pair[1]!r} (text goes in labels)")
        pairs.append((str(pair[0]), finite("Event", f"values[{pair[0]!r}]", pair[1])))
    return tuple(pairs)
