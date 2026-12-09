"""A HardwareInterface as hardware components and their live stream (hwc/1, PEP 0003).

A component is one addressable joint servo. Its five channels (like_keras CONTRACT §8) plus identity map onto the
HardwareInterface without renaming anything:

| channel  | HardwareInterface                       | rows from `samples(hw)`                                    |
|----------|-----------------------------------------|------------------------------------------------------------|
| state    | `read()` -> ServoState                  | one per joint per measured field, unit by the joint's kind |
| config   | `settings()` / `configure(**values)`    | one per setting, unit / low / high from its Value          |
| status   | `status()`                              | one per interface: `mode`                                  |
| dx       | `diagnostics()` -> DiagnosticRecord      | `level` and `message`                                      |
| logs     | `logs()` -> the LogRecord tail          | `count` and the `last` message                             |
| identity | `identity()`                            | contract, robot, bus, hash; can_id / sign / offset per joint |

`metrics()` stays beside the five, outside the contract.
"""

from __future__ import annotations

import time
from typing import Any

from dataclass_values import meta, plain

from robot_msgs.control.sample import Sample

CONTRACT_VERSION = "hwc/1"
"""The hardware component contract this module implements (robot_msgs PEP 0003). A change is hwc/2 and a new PEP."""

STATE_UNITS: dict[str, dict[str, str]] = {
    "revolute": {"position": "rad", "velocity": "rad/s", "effort": "N·m", "temperature": "°C", "voltage": "V",
                 "fault": ""},
    "prismatic": {"position": "m", "velocity": "m/s", "effort": "N", "temperature": "°C", "voltage": "V", "fault": ""},
}
"""ServoState field -> SI unit, per `ComponentSpec.kind` (fault is a unitless board code)."""

_STATE_FIELDS = ("position", "velocity", "effort", "temperature", "voltage", "fault")


def components(hw: Any) -> tuple[str, ...]:
    """The interface's components: its joint names, in table order."""
    return tuple(hw.joint_names)


def samples(hw: Any, now: float | None = None) -> tuple[Sample, ...]:
    """One snapshot of every channel of `hw` as `Sample` rows (see the module docstring).

    State rows come from ONE `read()`: `stamp` is the ServoState's header stamp (the source clock), `wall_s` the interface's
    `last_read_wall_s`. Every other row is interface-level: `component` is `hw.path`, `stamp` and `wall_s` are `now` (the host
    clock; `time.time()` when None). A joint's units follow its `ComponentSpec.kind` when the interface was built from a
    hardware folder, else revolute."""
    state = hw.read()
    wall = hw.last_read_wall_s
    now = time.time() if now is None else float(now)
    specs = _specs(hw)
    rows: list[Sample] = []
    source_stamp = float(state.header.stamp)
    for index, joint in enumerate(state.name):
        spec = specs.get(joint)
        units = STATE_UNITS[spec.kind if spec is not None else "revolute"]
        frame = (spec.frame or spec.name) if spec is not None else joint
        for name in _STATE_FIELDS:
            values = getattr(state, name)
            if values is None:
                continue
            value = int(values[index]) if name == "fault" else float(values[index])
            low = high = None
            if name == "position" and spec is not None and spec.position_range is not None:
                low, high = spec.position_range
            rows.append(Sample(joint, "state", name, value, units[name], frame, source_stamp, wall, low, high))
    owner = hw.path

    def row(channel: str, name: str, value: Any, unit: str = "", low: Any = None, high: Any = None,
            component: str = owner, stamp: float = now) -> None:
        rows.append(Sample(component, channel, name, value, unit, "", stamp, now, low, high))

    for name, declared in hw.settings().items():
        found = meta(declared) or {}
        row("config", name, _scalar(plain(declared)), found.get("unit") or "", found.get("low"), found.get("high"))
    row("status", "mode", hw.status())
    record = hw.diagnostics()
    row("dx", "level", record.level, stamp=float(record.header.stamp))
    row("dx", "message", record.message, stamp=float(record.header.stamp))
    logs = hw.logs()
    row("logs", "count", len(logs))
    row("logs", "last", logs[-1].message if logs else "", stamp=float(logs[-1].header.stamp) if logs else now)
    identity = hw.identity()
    for name, value in identity.items():
        if name == "joints":
            for joint, fields in value.items():
                for key, item in fields.items():
                    row("identity", key, _scalar(item), "rad" if key == "offset_rad" else "", component=joint)
        elif name == "boards":
            for board, fields in value.items():
                for key, item in fields.items():
                    row("identity", key, _scalar(item), component=board)
        else:
            row("identity", name, _scalar(value))
    return tuple(rows)


def _specs(hw: Any) -> dict[str, Any]:
    folder = getattr(hw, "hardware", None)
    if folder is None:
        return {}
    return {spec.name: spec for spec in folder.flat().components}


def _scalar(value: Any) -> float | int | str:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


__all__ = ["CONTRACT_VERSION", "STATE_UNITS", "components", "samples"]
