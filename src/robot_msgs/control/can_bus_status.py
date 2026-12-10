"""CanBusStatus — what a CAN / CAN-FD adapter reports about its bus: fault-confinement state, frame and error counts,
bitrates, and which adapter it is.

ROS has no standard message for this (can_msgs carries frames; ros2_socketcan keeps bus state in diagnostics), so it is
unmapped, like ServoSettings. Asked for by robot_models' ``can_bus`` contract (Pendulum Milestone 1, 2026-12-10): the
mjbots fdcanusb is a part read through the like_keras component interface like every other part, so its read must be a
robot_msgs message (like_keras records and transports only those).

WHY every count is optional (None = this adapter does not report it, never a made-up 0): an fdcanusb's ``can status``
prints protocol-status flags (``err warn busoff``) and last-error codes, not frame counts or the TEC/REC counters a
SocketCAN interface gives. Vendor fields without a slot here (the fdcanusb's ``lec`` / ``dlec``) ride in
``header.meta``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from robot_msgs._core import Msg, set_field
from robot_msgs.control.device_address import DEVICE_ADDRESS_TYPES, DeviceAddress
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

CAN_BUS_STATES = ("active", "warning", "passive", "bus_off")
"""ISO 11898-1 fault confinement, as every CAN controller reports it: error-active, error-warning (a counter above 96),
error-passive (above 127), bus-off (TEC above 255: the controller has left the bus)."""

_COUNTS = ("tx_frame_count", "rx_frame_count", "tx_error_count", "rx_error_count")
_BITRATES = ("nominal_bitrate", "data_bitrate")


def count_or_none(owner: str, name: str, value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner}.{name} is an int count, got {type(value).__name__} {value!r}")
    if value < 0:
        raise ValueError(f"{owner}.{name} is a count, never negative, got {value}")
    return value


def bitrate_or_none(owner: str, name: str, value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{owner}.{name} is a bitrate (bit/s), got a bool")
    rate = float(value)  # type: ignore[arg-type]
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"{owner}.{name} must be finite and > 0 bit/s, got {rate}")
    return rate


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CanBusStatus(Msg):
    """One CAN bus as its adapter sees it at `header.stamp` (`header.frame_id` the part's name, or empty).

    - `state`: one of `CAN_BUS_STATES` (``active`` / ``warning`` / ``passive`` / ``bus_off``).
    - `tx_frame_count`, `rx_frame_count`: frames sent / received since the adapter started; None when not reported.
    - `tx_error_count`, `rx_error_count`: the controller's transmit / receive error counters (TEC, REC); None when not
      reported.
    - `nominal_bitrate`, `data_bitrate`: bit/s, the arbitration phase and (CAN-FD) the data phase; None when unknown
      (`data_bitrate` None on a classic CAN bus).
    - `adapter`: which adapter this is, a robot_msgs `DeviceAddress` (an fdcanusb's ``Usb``, a pi3hat bus's ``Can``).
    """

    state: str = "active"
    tx_frame_count: int | None = None
    rx_frame_count: int | None = None
    tx_error_count: int | None = None
    rx_error_count: int | None = None
    nominal_bitrate: float | None = None
    data_bitrate: float | None = None
    adapter: DeviceAddress | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        if self.state not in CAN_BUS_STATES:
            raise ValueError(f"CanBusStatus.state must be one of {CAN_BUS_STATES}, got {self.state!r}")
        for name in _COUNTS:
            set_field(self, name, count_or_none("CanBusStatus", name, getattr(self, name)))
        for name in _BITRATES:
            set_field(self, name, bitrate_or_none("CanBusStatus", name, getattr(self, name)))
        if self.adapter is not None and not isinstance(self.adapter, DEVICE_ADDRESS_TYPES):
            raise TypeError(f"CanBusStatus.adapter is a robot_msgs DeviceAddress, got {type(self.adapter).__name__}")
