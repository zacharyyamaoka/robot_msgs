"""BTBlackboard — a behaviour tree's blackboard at one instant, each value as JSON text."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from robot_msgs._core import FrozenDict, Msg, set_field
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class BTBlackboard(Msg):
    """The root blackboard after a tick: key → the value's JSON text (`values()` reads them back).

    - `tree_id`, `tick`: the tree and root tick it belongs to; ``header.stamp``: the tree's clock (s).
    - `entries`: key → JSON text, keys sorted (`of()` sorts them), so equal boards are equal messages.

    WHY JSON text per key, not BTState's JSON values: a value of a free JSON shape has no one wire
    layout (a recorder's MCAP schema is fixed per type), while ``Mapping[str, str]`` has one; the
    text is exactly what robot_bt's JSON-lines trace writes for that key, so both read back alike.
    WHY a message of its own (2026-12-08): a trace writes the board only when it changed, between
    the status changes (`BTStatusChange`) it belongs to.
    """

    tree_id: str = ""
    tick: int = 0
    entries: Mapping[str, str] = field(default_factory=FrozenDict)
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        set_field(self, "tree_id", str(self.tree_id))
        if isinstance(self.tick, bool) or int(self.tick) != self.tick or self.tick < 0:
            raise ValueError(f"BTBlackboard.tick counts ticks, so a whole number ≥ 0; got {self.tick!r}")
        set_field(self, "tick", int(self.tick))
        for key, text in self.entries.items():
            if not isinstance(key, str) or not isinstance(text, str):
                raise ValueError(f"BTBlackboard.entries maps a key to JSON text; got {key!r}: {text!r}")
            try:
                json.loads(text)
            except ValueError:
                raise ValueError(f"BTBlackboard.entries[{key!r}] is not JSON text: {text!r}") from None
        set_field(self, "entries", FrozenDict(self.entries))

    @classmethod
    def of(cls, board: Mapping[str, Any], *, default: Callable[[Any], Any] | None = None, **fields: Any) -> BTBlackboard:
        """A blackboard's values as JSON text, keys sorted. `default` spells what JSON cannot (``json.dumps``'s
        own hook: robot_bt passes its ``json_value``); without it such a value raises TypeError."""
        entries = {str(key): json.dumps(board[key], default=default) for key in sorted(board)}
        return cls(entries=entries, **fields)

    def values(self) -> dict[str, Any]:
        """Key → the value, read back from its JSON text."""
        return {key: json.loads(text) for key, text in self.entries.items()}
