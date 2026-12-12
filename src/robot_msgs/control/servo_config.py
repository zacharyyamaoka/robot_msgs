"""ServoConfig — the knobs every servo board has: effort cap, velocity limit, watchdog timeout.

ROS has no message for this (ros2_control exposes them as hardware parameters), like `sensor.CameraConfig`. Asked for
by robotparts' `component.wire` gate (PEP 0010 §6, 2026-12-09): a servo's `settings` / `configure` ports must have a wire
layout so like_keras' DataRecorder records them. robot_models' servo contract re-exports this type (its fields, units and
checks moved here unchanged), so the part, the component and the recording carry one dataclass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from robot_msgs._core import Msg, alias_name, set_field
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

_FIELDS = ("max_effort", "max_velocity", "watchdog_timeout")


def _positive_or_none(name: str, value: object) -> float | None:
    # WHY these exact errors (TypeError for a bool, "must be finite and > 0"): robot_models' ServoConfig raised them,
    # and its callers and tests keep working against this type.
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"ServoConfig.{name} is a number, got a bool")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"ServoConfig.{name} must be finite and > 0, got {number}")
    return number


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class ServoConfig(Msg):
    """The configuration in effect on one servo from `header.stamp` on, `header.frame_id` the joint (or empty). SI; every field is
    `None` when not supported (a read) or to leave it as is (a configure).

    - `max_effort`: N.m, the cap on the board's output when a command names none (moteus ``servo.max_current_A`` x Kt).
    - `max_velocity`: rad/s, the board's velocity limit.
    - `watchdog_timeout`: s, how long the board holds a command before it stops on its own.

    Vendor knobs without a field here ride in `header.meta`.
    """

    max_effort: float | None = None
    max_velocity: float | None = None
    watchdog_timeout: float | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        for name in _FIELDS:
            set_field(self, name, _positive_or_none(name, getattr(self, name)))

# WHY the old registry name stays (0.38): recordings and MCAP files on disk carry it; that is data, so it decodes to this
# class for good. The Python alias it had in 0.37 is gone (every user was swept to the new name).
alias_name("control/ServoSettings", ServoConfig.type_name)

# WHY still a Python alias (0.39.1): driver_moteus still imports ServoSettings (its origin main until its Settings -> Config
# sweep lands, and the checkout at /home/bam/driver_moteus, a peer's branch), and robot_components' and
# robot_diagnostics' tests load that checkout's src by path beside this robot_msgs. Drop once driver_moteus is swept.
ServoSettings = ServoConfig
