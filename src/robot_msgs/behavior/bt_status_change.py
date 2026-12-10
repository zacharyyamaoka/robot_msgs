"""BTStatusChange — one node of a behaviour tree changed status: the tree's trace, one row at a time."""

from __future__ import annotations

from dataclasses import dataclass, field

from robot_msgs._core import Msg, set_field
from robot_msgs.behavior.bt_state import STATUSES
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class BTStatusChange(Msg):
    """One status transition of one node, on the tree's own clock (``header.stamp``, s, sim or wall).

    - `tree_id`: the tree that was ticked; `step`: the scenario step (0 outside a scripted run);
      `tick`: the root tick the change happened in.
    - `node`: the node's label; `path`: robot_bt's path (``"Bringup/Sequence/Home"``, ``#2`` for a
      repeated sibling); `kind`: ``action`` / ``condition`` / ``control`` / ``decorator`` / ``subtree``.
    - `status`: ``IDLE | RUNNING | SUCCESS | FAILURE``; `previous_status`: the same, or ``""``
      when the writer did not know it.

    WHY this shape: it is BehaviorTree.CPP's own transition log (StatusChangeLogger, FileLogger2:
    timestamp, node uid, prev_status, status) and ROS 2 nav2_msgs/BehaviorTreeStatusChange
    (timestamp, node_name, uid, previous_status, current_status), with robot_bt's path for the uid.
    WHY a message per row (2026-12-08): a recorder's typed backend (like_keras's MCAP) takes
    messages, not dict rows; the row order is the file order, so a recording replays row for row.
    """

    tree_id: str = ""
    step: int = 0
    tick: int = 0
    node: str = ""
    path: str
    kind: str = ""
    status: str
    previous_status: str = ""
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        for name in ("tree_id", "node", "path", "kind"):
            set_field(self, name, str(getattr(self, name)))
        if self.status not in STATUSES:
            raise ValueError(f"BTStatusChange.status is one of {STATUSES}; got {self.status!r}")
        if self.previous_status not in ("", *STATUSES):
            raise ValueError(
                f"BTStatusChange.previous_status is one of {STATUSES} or '' (not known); got {self.previous_status!r}"
            )
        for name in ("step", "tick"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 0:
                raise ValueError(f"BTStatusChange.{name} counts, so a whole number ≥ 0; got {value!r}")
            set_field(self, name, int(value))
