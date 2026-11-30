"""Retention — how much a store keeps, and what it does when full."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import integer, positive_or_none

FIFO, REFUSE = "fifo", "refuse"
WHEN_FULL = (FIFO, REFUSE)
"""``"fifo"`` drops the oldest data to make room (a ring buffer, ReductStore's FIFO quota);
``"refuse"`` keeps what it has and refuses new writes (nothing kept is ever lost)."""


@dataclass(frozen=True, eq=False, repr=False)
class Retention(Msg):
    """A store's limits: at most `max_bytes`, nothing older than `max_age_s`.

    - `max_bytes`: the quota (bytes, > 0).
    - `max_age_s`: data older than this is dropped (s, > 0); None keeps it until the quota.
    - `when_full`: one of `WHEN_FULL`, ``"fifo"`` (default) or ``"refuse"``.
    """

    max_bytes: int
    max_age_s: float | None = None
    when_full: str = FIFO

    def __post_init__(self) -> None:
        set_field(self, "max_bytes", integer("Retention", "max_bytes", self.max_bytes, minimum=1))
        set_field(self, "max_age_s", positive_or_none("Retention", "max_age_s", self.max_age_s))
        if self.when_full not in WHEN_FULL:
            raise ValueError(
                f"Retention.when_full must be one of {WHEN_FULL}, got {self.when_full!r}"
            )
        set_field(self, "when_full", str(self.when_full))
