"""CameraCommand — what a camera is told for its next frame: the exposure settings and where its optical frame is.

DEPRECATED (0.34): robot_models PEP 0013 step 2 makes a camera model's command two ports, `CameraSettings` and the
optical frame's `pose`, so nothing bundles them. Building one warns (DeprecationWarning) and still works.

The inner seam of a camera (robot_models' `camera_model` contract, PEP 0011 there): a camera's firmware twin (auto
exposure, the gimbal's loop) decides an exposure and a pose; the physics model under it renders the frame those give.
So this is a command to a camera MODEL, never to a real camera's outside (a real camera takes `CameraSettings` through
`configure`, and has no `command()`).

ROS has no message for this (exposure is a driver parameter; a gimbal's pose is a TF), so it is unmapped, like
CameraSettings.

WHY a new message and not two (0.32): the frame depends on both at once, and a command is one message on one wire;
robot_models' `Contract` names one command type. Zach, 2026-12-10: "just like there is the contract between the outside
world and the model there is a contract between the driver and the physics model".
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from robot_msgs._core import Msg
from robot_msgs.geometry import Pose
from robot_msgs.sensor.camera_settings import CameraSettings
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CameraCommand(Msg):
    """The exposure `settings` the next frame is taken with (`exposure_time` s, `gain` dB, ...; a field left None is
    the model's own default) and the `pose` of the camera's optical frame (x right, y down, z forward) in the scene's
    world, or None for the scene's own camera (a fixed mount, a MuJoCo camera's current pose)."""

    settings: CameraSettings = field(default_factory=CameraSettings)
    pose: Pose | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        # WHY deprecated (Zach, 2026-12-10, robot_models PEP 0013): an inner contract is "a plain function or callable,
        # something going in and something coming out"; a camera model takes CameraSettings and a pose as two ports.
        # stacklevel 3: __post_init__ <- the dataclass __init__ <- the caller who built it.
        warnings.warn("robot_msgs.sensor.CameraCommand is deprecated (0.34): a camera model takes two ports, "
                      "CameraSettings (robot_msgs.sensor) and pose (robot_msgs.geometry.Pose or None); pass them "
                      "separately (robot_models PEP 0013)", DeprecationWarning, stacklevel=3)
        if not isinstance(self.settings, CameraSettings):
            raise TypeError(f"CameraCommand.settings must be a robot_msgs CameraSettings, got {type(self.settings).__name__}")
        if self.pose is not None and not isinstance(self.pose, Pose):
            raise TypeError(f"CameraCommand.pose must be a robot_msgs Pose or None, got {type(self.pose).__name__}")
