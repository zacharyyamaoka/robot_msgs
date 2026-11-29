"""The measurements and outcomes of a mixed sequence, without device handles."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from robot_msgs._core import FrozenDict
from robot_msgs.behavior.bt_state import _frozen_json

if TYPE_CHECKING:
    from robot_msgs.control.run import SequenceRun
    from robot_msgs.sensor import JointState


@dataclass(frozen=True)
class CaptureRecord:
    """The captured frame, nearby measured joint sample, and peak absolute settle speed."""

    frame: Any
    joint_state: JointState | None
    stamp: float
    settle_residual: float | None
    settings: Mapping[str, object] = field(default_factory=FrozenDict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "settings", _frozen_json(self.settings, "capture settings"))


@dataclass(frozen=True)
class ConfigurationRecord:
    """A successful configuration write and readback, ordered with other configuration steps."""

    address: str
    key: str
    readback: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "readback", _frozen_json(self.readback, "configuration readback"))


@dataclass(frozen=True)
class Recording:
    """Evidence retained through the last completed step, including a failed joint run."""

    captures: Mapping[str, CaptureRecord] = field(default_factory=FrozenDict)
    runs: tuple[SequenceRun, ...] = ()
    status: Literal["done", "aborted"] = "done"
    reason: str = ""
    configurations: tuple[ConfigurationRecord, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "captures", FrozenDict(self.captures))
        object.__setattr__(self, "runs", tuple(self.runs))
        object.__setattr__(self, "configurations", tuple(self.configurations))
