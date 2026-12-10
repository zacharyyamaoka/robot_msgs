"""Path — poses in order, with no timing: ROS ``nav_msgs/Path``.

The simple thing a `WaypointTrajectory` builds on: ``trajectory.to_path()`` drops every parameter
and keeps the poses, so any pose viewer (rviz, Rerun, Viser) can draw where the tool is asked to go.
WHY its own type beside `PoseTrajectory` (Zach, 2026-12-05: "Path as the simple thing it builds on"):
a `PoseTrajectory` needs a strictly increasing time per pose, and a request has no times yet.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry import Pose, PoseStamped
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False)
class Path(Msg):
    """`poses` in order, each a `PoseStamped`; `header.frame_id` is the frame they share.

    A pose whose own `header.frame_id` is empty is in the path's frame. A pose naming another frame
    is refused: one path, one frame (bam_msgs v3: "all points should be for the same frame ID no?").
    """

    header: Header = field(default_factory=default_header)
    poses: tuple[PoseStamped, ...] = ()

    def __post_init__(self) -> None:
        expect_type("Path.header", self.header, Header)
        set_field(self, "poses", tuple(self.poses))
        frame = self.header.frame_id
        for i, pose in enumerate(self.poses):
            expect_type(f"Path.poses[{i}]", pose, PoseStamped)
            if pose.header.frame_id not in ("", frame):
                raise ValueError(
                    f"Path.poses[{i}] is in {pose.header.frame_id!r}, the path is in {frame!r}"
                )

    @classmethod
    def from_poses(cls, poses: tuple[Pose, ...] | list[Pose], frame_id: str = "") -> Path:
        """A path through plain `Pose`s, all in `frame_id`."""
        header = Header(frame_id=frame_id)
        return cls(header=header, poses=tuple(PoseStamped(header, pose) for pose in poses))

    def __len__(self) -> int:
        return len(self.poses)

    def __iter__(self) -> Iterator[PoseStamped]:
        return iter(self.poses)

    def __getitem__(self, index: int) -> PoseStamped:
        return self.poses[index]

    def positions(self) -> np.ndarray:
        """``(N, 3)`` positions in metres, for a line strip."""
        return np.array([pose.pose.position.as_array() for pose in self.poses]).reshape(-1, 3)

    def length(self) -> float:
        """Straight-line length through the poses, in metres."""
        points = self.positions()
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) else 0.0
