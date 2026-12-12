"""Deprecated module path (0.37): CameraSettings is now CameraConfig in `robot_msgs.sensor.camera_config`. WHY kept: callers that import the module path keep
working until every user is swept (Zach, 2026-12-11: "settings are just configuration")."""

from robot_msgs.sensor.camera_config import CameraConfig, CameraSettings

__all__ = ["CameraConfig", "CameraSettings"]
