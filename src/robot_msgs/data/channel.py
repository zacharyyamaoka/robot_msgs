"""Channel — one named stream a recorder can keep."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import name


@dataclass(frozen=True, eq=False, repr=False)
class Channel(Msg):
    """One stream to record: its `name` and the `schema` of what flows on it.

    - `name`: the topic or path (``"/camera/color"``). An MCAP channel topic, a Rerun entity
      path, a ReductStore entry: the same noun in each backend.
    - `schema`: the message type on it, as a robot_msgs `type_name` (``"sensor/Image"``) or any
      schema name the backend knows (``"sensor_msgs/msg/Image"``).
    """

    name: str
    schema: str

    def __post_init__(self) -> None:
        set_field(self, "name", name("Channel", "name", self.name))
        set_field(self, "schema", name("Channel", "schema", self.schema))
