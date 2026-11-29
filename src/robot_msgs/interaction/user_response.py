"""UserResponse — one thing the robot says about one request, on the one response stream."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.interaction.user_request import non_empty
from robot_msgs.std.header import Header

RECEIVED, ACCEPTED, REFUSED, RUNNING, DONE, ANSWER = (
    "received",
    "accepted",
    "refused",
    "running",
    "done",
    "answer",
)
RESPONSE_STATUSES = (RECEIVED, ACCEPTED, REFUSED, RUNNING, DONE, ANSWER)
"""A request's lifecycle: received, then accepted | refused, then running, then done. A query
gets an answer instead of accepted/running/done."""


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class UserResponse(Msg):
    """The robot's word on the request `request_id`, at `header.stamp`.

    - `request_id`: the sender's id, echoed, so a caller follows its own request on the shared
      stream.
    - `status`: ``"received"`` (every request gets at least this), ``"accepted"`` or
      ``"refused"``, ``"running"``, ``"done"``, or ``"answer"`` for a query.
    - `text`: one line for a person: what was accepted, why it was refused, the answer itself.

    WHY a stream of these, not a return value: the robot answers at its own rate, as a sensor
    publishes, and no sender ever blocks on it (Zach, 2026-11-29).
    """

    header: Header
    request_id: str
    status: str
    text: str = ""

    def __post_init__(self) -> None:
        expect_type("UserResponse.header", self.header, Header)
        set_field(self, "request_id", non_empty("UserResponse.request_id", self.request_id))
        status = str(self.status)
        if status not in RESPONSE_STATUSES:
            raise ValueError(
                f"UserResponse.status must be one of {RESPONSE_STATUSES}, got {status!r}"
            )
        set_field(self, "status", status)
        set_field(self, "text", str(self.text))
