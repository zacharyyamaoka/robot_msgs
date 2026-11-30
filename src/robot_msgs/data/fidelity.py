"""Fidelity — how densely a stream is kept."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import name, non_negative_seconds


@dataclass(frozen=True, eq=False, repr=False)
class Fidelity(Msg):
    """How densely to keep the streams: `rate_hz` for numbers, `image_rate_hz` for images.

    - `rate_hz`, `image_rate_hz`: samples kept per second (Hz, >= 0; 0 keeps none). BAM's
      always-on low-rate log today is 2 Hz / 0.2 Hz.
    - `compression`: the codec name the backend applies (``"none"``, ``"zstd"``, ``"lz4"``,
      ``"h264"``); intent only, a backend refuses a codec it lacks.
    """

    rate_hz: float
    image_rate_hz: float
    compression: str = "none"

    def __post_init__(self) -> None:
        set_field(self, "rate_hz", non_negative_seconds("Fidelity", "rate_hz", self.rate_hz))
        set_field(
            self,
            "image_rate_hz",
            non_negative_seconds("Fidelity", "image_rate_hz", self.image_rate_hz),
        )
        set_field(self, "compression", name("Fidelity", "compression", self.compression))
