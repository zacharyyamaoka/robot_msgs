"""Deprecated module path (0.37): ServoSettings is now ServoConfig in `robot_msgs.control.servo_config`. WHY kept: callers that import the module path keep
working until every user is swept (Zach, 2026-12-11: "settings are just configuration")."""

from robot_msgs.control.servo_config import ServoConfig, ServoSettings

__all__ = ["ServoConfig", "ServoSettings"]
