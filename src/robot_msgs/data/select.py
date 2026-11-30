"""select_windows — the intent, executed: which spans of the ring a policy keeps."""

from __future__ import annotations

import math
from collections.abc import Iterable

from robot_msgs.data.event import Event
from robot_msgs.data.recording_policy import RecordingPolicy
from robot_msgs.data.recording_ref import RecordingRef

DAY_S = 86_400.0


def select_windows(
    events: Iterable[Event], policy: RecordingPolicy, *, store: str = "ring"
) -> tuple[RecordingRef, ...]:
    """The windows `policy` keeps for `events`, merged, as references into `store`, in time order.

    1. Each event's span widens by its trigger's `Window` (before its start, after its end).
    2. One trigger's overlapping or touching spans merge, so a burst is one window.
    3. Each trigger keeps its first `budget_per_day` windows per UTC day, earliest first; a
       window's day is that of the first event in it (``floor(event.start / 86400)``).
    4. The kept windows of all triggers merge again into non-overlapping references.

    An event whose `trigger_id` the policy lacks is refused (ValueError naming it): a typo must
    not read as "nothing to keep". Pure and stdlib-only.
    """
    by_trigger: dict[str, list[tuple[float, float, float]]] = {}
    for event in events:
        try:
            trigger = policy.trigger(event.trigger_id)
        except KeyError:
            raise ValueError(
                f"event trigger_id {event.trigger_id!r} is not a trigger of the policy "
                f"({[t.id for t in policy.triggers]})"
            ) from None
        start, end = trigger.window.around(event.start, event.end)
        by_trigger.setdefault(trigger.id, []).append((start, end, event.start))

    kept: list[tuple[float, float]] = []
    for trigger_id, spans in by_trigger.items():
        budget = policy.trigger(trigger_id).budget_per_day
        spent: dict[int, int] = {}
        for start, end, first_event in _merge(spans):
            day = math.floor(first_event / DAY_S)
            if spent.get(day, 0) < budget:
                spent[day] = spent.get(day, 0) + 1
                kept.append((start, end))

    return tuple(
        RecordingRef(store=store, key=f"window/{start!r}-{end!r}", start=start, end=end)
        for start, end, _ in _merge([(start, end, start) for start, end in kept])
    )


def _merge(spans: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Sorted spans with overlapping or touching ones joined; the third item is the earliest
    event start inside each joined span."""
    merged: list[list[float]] = []
    for start, end, first in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = min(merged[-1][2], first)
        else:
            merged.append([start, end, first])
    return [(start, end, first) for start, end, first in merged]
