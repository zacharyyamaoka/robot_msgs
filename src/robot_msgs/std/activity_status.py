"""ActivityStatus — what one component is doing now, on its own port: a fixed word and its free detail.

Zach, 2026-12-12: "Who reads the mode and lifecycle? I feel that actually other machines reach that. wheres no other
machines should be reading the diagonsitics which are design for humans so for that reason I want to split thoose ...
ok lifecycle, mode, activity, dx each get their own port".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std.component_status import _CODE, ACTIVITIES, Activity
from robot_msgs.std.header import Header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class ActivityStatus(Msg):
    """What a component is doing inside its mode, for machines (a behaviour tree, a cell's controller).

    - `activity`: an `Activity` word, ``idle`` / ``running`` / ``succeeded`` / ``failed`` (BehaviorTree.CPP's
      NodeStatus); stored as the plain word.
    - `code` + `message`: the component's own detail, a dotted lowercase code (``"homing.j2"``, the same spelling as a
      LogRecord event code) and one sentence.
    - key values: ``header.meta`` (str -> str), read back as `values`.

    WHY a record and not a plain str like the lifecycle and mode ports: the detail is machine-usable (a tree waits
    for ``succeeded`` of ``homing.j2``), so it needs fields. Lifecycle and mode are one word each.
    The field order is the cross-process layout, so it never changes.
    """

    header: Header
    path: str
    activity: str = "idle"
    code: str = ""
    message: str = ""

    def __post_init__(self) -> None:
        expect_type("ActivityStatus.header", self.header, Header)
        set_field(self, "path", str(self.path))
        activity = self.activity.value if isinstance(self.activity, StrEnum) else str(self.activity)
        if activity not in ACTIVITIES:
            raise ValueError(f"ActivityStatus.activity must be one of {ACTIVITIES}, got {activity!r}")
        set_field(self, "activity", activity)
        code = str(self.code)
        if code and not _CODE.fullmatch(code):
            raise ValueError(f"ActivityStatus.code {code!r} is a dotted lowercase code, like 'homing.j2'")
        set_field(self, "code", code)
        set_field(self, "message", str(self.message))

    @property
    def values(self) -> dict[str, str]:
        """The component's key values (``header.meta``)."""
        return dict(self.header.meta)

    @property
    def where(self) -> str:
        """One line: ``"running homing.j2"``."""
        return f"{self.activity} {self.code}" if self.code else self.activity


__all__ = ["Activity", "ActivityStatus"]
