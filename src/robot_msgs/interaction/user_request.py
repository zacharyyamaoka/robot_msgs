"""UserRequest — anything a user asks a robot, on the one request stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std.header import Header


def non_empty(label: str, value: Any) -> str:
    """`value` as a non-empty string; an empty or whitespace-only one is refused."""
    text = str(value)
    if not text.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return text


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class UserRequest(Msg):
    """One thing a user asked, as it arrives on the robot's request stream.

    - `header.stamp`: when the user asked (s).
    - `request_id`: the sender's id for this request, unique per sender. The robot never makes
      one up; it echoes this on every `UserResponse` about the request.
    - `source`: who asked: a user or agent name (``"zach"``, ``"goal_owner_agent"``). The robot
      looks up permissions and priority by it.
    - `text`: the user's raw words, always, even when a subclass carries them parsed. WHY: a
      replay after a parser change is unambiguous, and a log or a language model reads it as is.

    Send a subclass (`TextRequest`, `CommandRequest`, `TeleopRequest`); a robot that reads a kind
    it does not know refuses it by id. WHY one base, not a union: one typed stream carries every
    kind, and a new modality is a new subclass, not a new input.
    """

    header: Header
    request_id: str
    source: str
    text: str

    def __post_init__(self) -> None:
        name = type(self).__name__
        expect_type(f"{name}.header", self.header, Header)
        set_field(self, "request_id", non_empty(f"{name}.request_id", self.request_id))
        set_field(self, "source", non_empty(f"{name}.source", self.source))
        set_field(self, "text", str(self.text))
