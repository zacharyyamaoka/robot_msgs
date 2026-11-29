"""TextRequest — free text or a slash command, parsed by the robot."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs.interaction.user_request import UserRequest


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class TextRequest(UserRequest):
    """A line of text (chat, voice transcript, ``/home``) the robot parses itself.

    `text` is the whole request. WHY no parsed fields: "text is generic IO, the robot inside can
    parse it" (Zach, 2026-11-29); the parser lives in the robot, so it can change without
    touching any sender.
    """
