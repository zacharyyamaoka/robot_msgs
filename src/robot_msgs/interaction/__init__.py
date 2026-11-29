"""interaction — what a user says to a robot, and what the robot says back.

WHY a domain of its own (Zach, Daily Note 2026-11-29): "the user is just another sensor of the
robot". A person, a chat, a CLI, an SDK call or another agent all write `UserRequest`s onto one
stream the robot reads like any sensor; the robot writes `UserResponse`s onto one stream back,
like any actuator ("UserRequest Stream and UserResponse Actuator basically").

- **Streams only, never a blocking request/response.** A sender never waits inside a call: it
  publishes a request and follows its own `request_id` on the response stream. WHY (Zach): "we
  don't want strange blocking requests".
- **Every request gets at least a receipt** (``"received"``), then accepted | refused, running,
  done (or an ``"answer"`` for a query). The robot only echoes the sender's `request_id`.
- **Every request keeps the user's raw words in `text`**, even one already parsed at the edge
  (`CommandRequest`, `TeleopRequest`). WHY (prior art: chat logs, LLM tool calls, MCP): a replay
  after a parser change stays unambiguous, and a log or a language model can read what was meant.
- **Message types only: no Robot, Deployment or front-end type lives here.** The stream is a
  sensor component inside the robot System (an input `user_requests: UserRequest`, a
  `UserResponse` stream out); front-ends (chat, CLI, SDK) append from outside. WHY (Zach, Daily
  Note 2026-11-29): "You can wire to a deployment BUT that needs to be done from the inside".
- SI as everywhere in robot_msgs: `TeleopRequest.velocity` is rad/s (m/s for a prismatic joint);
  a front-end that speaks degrees converts at its edge.

Prior art and the comparison of boundary variants: vault note "Robot Text Interface — LLM-Facing
Robot APIs, Prior Art (2026-11-29)"; the runnable comparison is like_keras
``examples/user_text`` (V2 is these types).
"""

from robot_msgs.interaction.user_request import UserRequest

# isort: split
# WHY after UserRequest: each request kind subclasses it.
from robot_msgs.interaction.command_request import CommandRequest
from robot_msgs.interaction.teleop_request import TeleopRequest
from robot_msgs.interaction.text_request import TextRequest
from robot_msgs.interaction.user_response import (
    ACCEPTED,
    ANSWER,
    DONE,
    RECEIVED,
    REFUSED,
    RESPONSE_STATUSES,
    RUNNING,
    UserResponse,
)

__all__ = [
    "ACCEPTED",
    "ANSWER",
    "DONE",
    "RECEIVED",
    "REFUSED",
    "RESPONSE_STATUSES",
    "RUNNING",
    "CommandRequest",
    "TeleopRequest",
    "TextRequest",
    "UserRequest",
    "UserResponse",
]
