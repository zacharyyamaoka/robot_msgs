"""The description, configuration and calibrated values for one robot copy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from robot_msgs._core import FrozenDict
from robot_msgs.robot.robot_config import RobotConfig


@dataclass(frozen=True)
class RobotCopy:
    """The static arguments of a skill for one robot.

    The description keeps its native type from the description provider.
    `None` parameters select nominal values.
    """

    description: object
    config: RobotConfig
    parameters: Mapping[str, object] | None

    def __post_init__(self) -> None:
        if not isinstance(self.config, RobotConfig):
            raise TypeError("RobotCopy.config must be a RobotConfig")
        if self.parameters is not None:
            object.__setattr__(self, "parameters", FrozenDict(self.parameters))
