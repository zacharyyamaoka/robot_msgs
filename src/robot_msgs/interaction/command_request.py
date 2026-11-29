"""CommandRequest — a verb and its arguments, already parsed at the edge (a CLI, an SDK)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from robot_msgs._core import set_field
from robot_msgs.interaction.user_request import UserRequest, non_empty


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CommandRequest(UserRequest):
    """A command a front-end already parsed: `verb` (a skill name) and its numeric `args`.

    - `verb`: the robot's name for the skill (``"home"``, ``"jog"``). A verb the robot does not
      know is refused by id, never dropped.
    - `args`: the skill's numbers, in SI (rad, m, s), as Python floats; ``()`` for none.
    - `text`: what the user typed or called (``"/home"``, ``"robot.home()"``), kept as said.
    """

    verb: str
    args: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        set_field(self, "verb", non_empty("CommandRequest.verb", self.verb))
        if isinstance(self.args, (str, bytes)):
            raise TypeError(f"CommandRequest.args is a tuple of numbers, got {self.args!r}")
        args = tuple(float(arg) for arg in self.args)
        if not all(math.isfinite(arg) for arg in args):
            raise ValueError(f"CommandRequest.args must be finite, got {args}")
        set_field(self, "args", args)
