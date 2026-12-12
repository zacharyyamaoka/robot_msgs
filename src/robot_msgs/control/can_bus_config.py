"""CanBusConfig — the knobs a CAN / CAN-FD adapter has for its bus: nominal and data bitrate, FD frames, termination.

ROS has no message for this (ros2_socketcan / ip-link keep them as interface parameters), like ServoConfig. The
settings of robot_models' ``can_bus`` contract (Pendulum Milestone 1, 2026-12-10), a robot_msgs message so like_keras'
DataRecorder records a part's ``settings`` / ``configure`` ports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from robot_msgs._core import Msg, alias_name, set_field
from robot_msgs.control.can_bus_status import bitrate_or_none
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

_BITRATES = ("nominal_bitrate", "data_bitrate")
_SWITCHES = ("fd", "termination")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CanBusConfig(Msg):
    """The configuration in effect on one bus from `header.stamp` on. Every field is `None` when not supported (a read) or to
    leave it as is (a configure).

    - `nominal_bitrate`: bit/s, the arbitration phase (moteus: 1 Mbit/s).
    - `data_bitrate`: bit/s, the CAN-FD data phase with bitrate switching (moteus: 5 Mbit/s).
    - `fd`: True = frames go out as CAN-FD.
    - `termination`: True = the adapter's own 120 ohm terminator is switched in.

    Vendor knobs without a field here ride in `header.meta`.
    """

    nominal_bitrate: float | None = None
    data_bitrate: float | None = None
    fd: bool | None = None
    termination: bool | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        for name in _BITRATES:
            set_field(self, name, bitrate_or_none("CanBusConfig", name, getattr(self, name)))
        for name in _SWITCHES:
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise TypeError(f"CanBusConfig.{name} is a bool switch, got {type(value).__name__} {value!r}")

# WHY the old registry name stays (0.38): recordings and MCAP files on disk carry it; that is data, so it decodes to this
# class for good. The Python alias it had in 0.37 is gone (every user was swept to the new name).
alias_name("control/CanBusSettings", CanBusConfig.type_name)

# WHY still a Python alias (0.39.1): driver_moteus still imports CanBusSettings (its origin main until its Settings -> Config
# sweep lands, and the checkout at /home/bam/driver_moteus, a peer's branch), and robot_components' and
# robot_diagnostics' tests load that checkout's src by path beside this robot_msgs. Drop once driver_moteus is swept.
CanBusSettings = CanBusConfig
