"""RgbdFrame — a colour image and the depth image registered to it, taken together: an RGBD camera's one read.

ROS has no single message for this (sensor_msgs carries the two as separate Image topics, synchronised by the
subscriber; realsense2_camera_msgs/RGBD and rtabmap_msgs/RGBDImage are driver packages), so it is unmapped, like
CameraSettings.

WHY here (0.29): it was robot_models.interfaces.camera.RgbdFrame, proposed for robot_msgs.sensor in robot_models
docs/peps/0005-part-outsides.md. like_keras records and transports only robot_msgs messages, so an RGBD camera's reads
could not be recorded or sent; robot_models now re-exports this class (same fields, same checks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from robot_msgs._core import Msg
from robot_msgs.sensor.image import Image
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class RgbdFrame(Msg):
    """A colour image and the depth image registered to it, taken together. `depth` is 16UC1 (mm) or 32FC1 (m), as ROS."""

    color: Image
    depth: Image
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        for name in ("color", "depth"):
            if not isinstance(getattr(self, name), Image):
                raise TypeError(f"RgbdFrame.{name} must be a robot_msgs Image, got {type(getattr(self, name)).__name__}")
