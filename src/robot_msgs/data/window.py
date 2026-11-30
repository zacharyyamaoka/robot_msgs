"""Window — how much context to keep around an event."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import non_negative_seconds


@dataclass(frozen=True, eq=False, repr=False)
class Window(Msg):
    """Keep `before_s` before an event starts and `after_s` after it ends (s, >= 0).

    The Isaac ROS data recorder's ``look_back_window``, Viam's ``window_seconds``, rosbag2's
    snapshot: the high-fidelity span a trigger saves out of the ring.
    """

    before_s: float
    after_s: float

    def __post_init__(self) -> None:
        set_field(self, "before_s", non_negative_seconds("Window", "before_s", self.before_s))
        set_field(self, "after_s", non_negative_seconds("Window", "after_s", self.after_s))

    def around(self, start: float, end: float) -> tuple[float, float]:
        """The span kept for an event from `start` to `end`."""
        return (start - self.before_s, end + self.after_s)
