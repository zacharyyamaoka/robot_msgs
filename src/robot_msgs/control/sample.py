"""Sample — one row of a hardware component's live stream (hwc/1, PEP 0003).

`stamp` is the SOURCE clock (sim time on a simulated backend, the backend's time on real); `wall_s` is the host's wall clock
when the interface received it; ``age_s(now) = now - wall_s``. WHY two clocks: a simulator's time says nothing about how
stale a row is on the screen, and a host clock says nothing about when the plant was in that state.
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_CHANNELS: tuple[str, ...] = ("state", "config", "status", "dx", "logs", "identity")
"""The channels a row may belong to: like_keras CONTRACT §8's five (state, config, status, dx, logs) plus identity."""


@dataclass(frozen=True)
class Sample:
    """`component`'s `field` on `channel` is `value` in `unit`, in `frame`, at source time `stamp`, received at host time
    `wall_s`; `low` / `high` the declared range when there is one."""

    component: str
    channel: str
    field: str
    value: float | int | str
    unit: str
    frame: str
    stamp: float
    wall_s: float
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        if self.channel not in SAMPLE_CHANNELS:
            raise ValueError(f"Sample.channel {self.channel!r} is not one of {SAMPLE_CHANNELS}")

    def age_s(self, now: float) -> float:
        """Seconds since the host received this row: ``now - wall_s``."""
        return float(now) - self.wall_s


__all__ = ["SAMPLE_CHANNELS", "Sample"]
