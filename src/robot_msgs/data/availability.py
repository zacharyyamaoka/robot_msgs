"""Availability — where a span of recorded data is, as seen from the reader."""

from __future__ import annotations


class Availability:
    """The six answers to "can I read this span?". Plain strings, so they travel in JSON and MCAP unchanged.

    - ``here``: on this machine, readable now.
    - ``at_edge``: recorded, still only on the robot; ask for it (Upload/Download `request`).
    - ``in_pool``: in the fleet pool, not on this machine; download it.
    - ``retired``: deleted by retention; gone.
    - ``unrecorded``: no run covered it.
    - ``missing``: a run lists it but nobody can say where it is (a partial cache with no state).

    WHY one vocabulary: it replaces data_recorder's `Gap.reason` and fleet_pool's `Span.status`, so a dashboard, a
    training set and an upload policy say the same thing about the same span.
    """

    HERE = "here"
    AT_EDGE = "at_edge"
    IN_POOL = "in_pool"
    RETIRED = "retired"
    UNRECORDED = "unrecorded"
    MISSING = "missing"


AVAILABILITY = (
    Availability.HERE,
    Availability.AT_EDGE,
    Availability.IN_POOL,
    Availability.RETIRED,
    Availability.UNRECORDED,
    Availability.MISSING,
)


def availability(owner: str, value: object) -> str:
    """`value` if it is one of the six, else ValueError naming `owner`."""
    if value not in AVAILABILITY:
        raise ValueError(f"{owner} must be one of {AVAILABILITY}, got {value!r}")
    return str(value)
