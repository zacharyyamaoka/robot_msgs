"""HardwareDescription — what hardware exists and how to talk to it (hwc/1, PEP 0003).

A hardware folder's `hardware.py` exports one as ``HARDWARE``. It is the hardware's own record: the bus, one `ComponentSpec`
per joint servo, the transports, the interface settings of record, which backends it can run on and its sub-assemblies.
`robot_config()` turns it into the `RobotConfig` (JointTable + transports) a `HardwareInterface` connects to, so the folder is
the one place a CAN id lives.

WHY one bus per description in v1: both robots of this run (the CAN 11 pendulum, the five-bar) sit on one fdcanusb each. A
multi-bus cell is hwc/2 (PEP 0003, Known limits).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from robot_msgs._core import FrozenDict
from robot_msgs.control.component_spec import ComponentSpec

if TYPE_CHECKING:
    from robot_msgs.robot import RobotConfig


@dataclass(frozen=True)
class HardwareDescription:
    """One robot's (or sub-assembly's) hardware.

    - `name`, `version`: what it is (``"pendulum_can11"``, ``"v1"``); `bus`: its one transport key (``"fdcanusb:<serial>"``).
    - `components`: its `ComponentSpec`s, unique names; `transports`: bus -> device.
    - `settings`: interface settings of record, keyed exactly as `HardwareInterface.settings()`.
    - `backends`: backend name -> a key its owner understands (opaque here; sim2real reads it).
    - `children`: sub-assembly folder names; `frame`: the robot base frame; `sources`: field -> where its value came from.
    """

    name: str
    version: str
    bus: str
    components: tuple[ComponentSpec, ...] = ()
    transports: Mapping[str, str] = field(default_factory=FrozenDict)
    settings: Mapping[str, float] = field(default_factory=FrozenDict)
    backends: Mapping[str, str] = field(default_factory=FrozenDict)
    children: tuple[str, ...] = ()
    frame: str = ""
    sources: Mapping[str, str] = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        for name in ("name", "version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"HardwareDescription.{name} must be a non-empty string, got {getattr(self, name)!r}")
        if not isinstance(self.bus, str) or not self.bus or "#" in self.bus:
            raise ValueError(f"HardwareDescription {self.name!r}: bus must be a non-empty transport key without '#', "
                             f"got {self.bus!r}")
        components = tuple(self.components)
        seen: set[str] = set()
        for spec in components:
            if not isinstance(spec, ComponentSpec):
                raise TypeError(f"HardwareDescription {self.name!r}: components must be ComponentSpec, got "
                                f"{type(spec).__name__}")
            if spec.name in seen:
                raise ValueError(f"HardwareDescription {self.name!r}: component {spec.name!r} appears twice")
            seen.add(spec.name)
        _set(self, "components", components)
        children = tuple(str(child) for child in self.children)
        for child in children:
            if not child or "/" in child or child.startswith(".") or child == "calibration":
                raise ValueError(f"HardwareDescription {self.name!r}: child {child!r} is not a plain sub-folder name")
        if len(set(children)) != len(children):
            raise ValueError(f"HardwareDescription {self.name!r}: duplicate children {children}")
        _set(self, "children", children)
        _set(self, "transports", FrozenDict((str(k), str(v)) for k, v in dict(self.transports).items()))
        stray = sorted(set(self.transports) - {self.bus})
        if stray:
            raise ValueError(f"HardwareDescription {self.name!r}: transports for {stray}, but its one bus is {self.bus!r}")
        _set(self, "settings", FrozenDict((str(k), v) for k, v in dict(self.settings).items()))
        _set(self, "backends", FrozenDict((str(k), str(v)) for k, v in dict(self.backends).items()))
        _set(self, "sources", FrozenDict((str(k), str(v)) for k, v in dict(self.sources).items()))
        _set(self, "frame", str(self.frame))

    def robot_config(self) -> RobotConfig:
        """This hardware as a `RobotConfig`: ``RobotConfig.for_hardware(name, JointTable(bus, {c.name: Servo(...)}), transports)``."""
        from robot_msgs.control.joint_table import JointTable, Servo  # noqa: PLC0415
        from robot_msgs.robot import RobotConfig  # noqa: PLC0415  WHY lazy: robot reads control

        table = JointTable(bus=self.bus, joints={c.name: Servo(can_id=c.can_id, sign=c.sign, offset_rad=c.offset_rad)
                                                 for c in self.components})
        # WHY none without components: RobotConfig refuses a transport no joint is on (a parent whose joints all live in
        # its children; its folder's robot_config() flattens first).
        return RobotConfig.for_hardware(self.name, table, dict(self.transports) if self.components else None)

    def component(self, name: str) -> ComponentSpec:
        """The component named `name` (KeyError listing the names when there is none)."""
        for spec in self.components:
            if spec.name == name:
                return spec
        raise KeyError(f"HardwareDescription {self.name!r} has no component {name!r}; it has "
                       f"{[c.name for c in self.components]}")


def _set(description: object, name: str, value: object) -> None:
    object.__setattr__(description, name, value)


__all__ = ["HardwareDescription"]
