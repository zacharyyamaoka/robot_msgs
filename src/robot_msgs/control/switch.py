"""SwitchCommand / SwitchState / SwitchConfig (0.35) — one on/off switch: switch it, what it reads back, its watchdog.

The messages of robot_drivers' ``switch`` outside, one outside with kinds as cameras are (``switch/light`` now; a
vacuum or an air valve on the same relay boards later). Moved here unchanged from driver_iot_relay's LightCommand /
LightState (2026-12-10), so like_keras records and transports a relay-switched part's command and read.

WHY on/off only (Zach, 2026-12-03, on the relay): "the object here is a hardware relay. so its very simple interface just
supports on and off". A dimmer's ``level`` (0..1) can be added later without breaking ``on``.

WHY SwitchConfig is a message here (as ServoConfig, 0.27): a settings dataclass with no wire layout is skipped by
like_keras' DataRecorder on a part's `settings` / `configure` ports, and a driver's D1 codec converts all three.

ROS has no message for a named, stamped switch (std_msgs/Bool carries neither), so these are unmapped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from robot_msgs._core import Msg, alias_name, set_field
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


def _one_name(owner: str, name: Any) -> tuple[str, ...]:
    names = (name,) if isinstance(name, str) else tuple(name)
    if len(names) != 1 or not all(isinstance(item, str) and item for item in names):
        raise ValueError(f"{owner}.name must name one switch, got {name!r}")
    return names


def _check_on(owner: str, on: Any) -> None:
    # WHY no coercion: a 1 or "on" from a hand-written config is a bug to surface, not a guess to make.
    if not isinstance(on, bool):
        raise TypeError(f"{owner}.on must be a bool, got {type(on).__name__} {on!r}")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class SwitchCommand(Msg):
    """Switch the one switch named `name` on (`on=True`) or off. One name, as a `ServoCommand` names its joint;
    a bare string is wrapped. `header.stamp` is when the command was sent (s)."""

    name: tuple[str, ...]
    on: bool
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        set_field(self, "name", _one_name("SwitchCommand", self.name))
        _check_on("SwitchCommand", self.on)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class SwitchState(Msg):
    """Whether the one switch named `name` is on, as the device reads it back (never what was last asked).
    `header.stamp` is when it was read (s)."""

    name: tuple[str, ...]
    on: bool
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        set_field(self, "name", _one_name("SwitchState", self.name))
        _check_on("SwitchState", self.on)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class SwitchConfig(Msg):
    """The configuration in effect on one switch from `header.stamp` on, `header.frame_id` the switch (or empty). `None` when
    not supported (a read) or to leave it as is (a configure).

    - `watchdog_timeout`: s; the device switches off on its own after this long without a command or keep-alive,
      `0` = never (latched). The dead-man that stops lit halogens over a still belt.

    Vendor knobs without a field here ride in `header.meta`.
    """

    watchdog_timeout: float | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        value = self.watchdog_timeout
        if value is None:
            return
        if isinstance(value, bool):
            raise TypeError("SwitchConfig.watchdog_timeout is a number, got a bool")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"SwitchConfig.watchdog_timeout must be finite and >= 0, got {number}")
        set_field(self, "watchdog_timeout", number)

# WHY an alias (0.37, Settings -> Config, Zach 2026-12-11: "settings are just configuration"): the same class under its
# old name, and the old registry name still decodes. Remove once every user is swept to SwitchConfig.
SwitchSettings = SwitchConfig
alias_name("control/SwitchSettings", SwitchConfig.type_name)


__all__ = ["SwitchCommand", "SwitchConfig", "SwitchState"]
