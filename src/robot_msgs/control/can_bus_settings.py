"""Deprecated module path (0.37): CanBusSettings is now CanBusConfig in `robot_msgs.control.can_bus_config`. WHY kept: callers that import the module path keep
working until every user is swept (Zach, 2026-12-11: "settings are just configuration")."""

from robot_msgs.control.can_bus_config import CanBusConfig, CanBusSettings

__all__ = ["CanBusConfig", "CanBusSettings"]
