"""Bounded, deterministic open-loop excitation in an effort drive."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from robot_msgs._core import Msg, set_field


@dataclass(frozen=True, eq=False, repr=False)
class Excitation(Msg):
    """Linear chirp or three-tone multisine over a frequency band in Hz.

    `amplitude` bounds the absolute effort (N·m or N), `duration` is in seconds.
    A multisine uses both band endpoints and their midpoint, with equal amplitudes.
    """

    kind: Literal["chirp", "multisine"]
    amplitude: float
    band: tuple[float, float]
    duration: float

    def __post_init__(self) -> None:
        if self.kind not in ("chirp", "multisine"):
            raise ValueError(f"Excitation.kind must be chirp or multisine, got {self.kind!r}")
        band = tuple(map(float, self.band))
        if len(band) != 2 or not (0.0 < band[0] < band[1] < math.inf):
            raise ValueError("Excitation.band must be two increasing positive frequencies in Hz")
        set_field(self, "band", band)
        for name in ("amplitude", "duration"):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"Excitation.{name} must be finite and positive")
            set_field(self, name, value)
        if not math.isfinite(math.tau * (band[1] * self.duration)):
            raise ValueError("Excitation phase must stay finite over its declared band and duration")

    def effort_at(self, elapsed: float) -> float:
        """Evaluate the effort at a drive-relative time in seconds."""
        if not 0.0 < elapsed < self.duration:
            return 0.0
        start, end = self.band
        if self.kind == "chirp":
            frequency_change = (end - start) * (elapsed / self.duration)
            cycles = (start + 0.5 * frequency_change) * elapsed
            return self.amplitude * math.sin(math.tau * cycles)
        middle = start + 0.5 * (end - start)
        waves = (math.sin(math.tau * (frequency * elapsed)) for frequency in (start, middle, end))
        return self.amplitude * (sum(waves) / 3.0)
