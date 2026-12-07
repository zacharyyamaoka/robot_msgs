"""LogRecord — one line a component logged: who, at which step, how loud, and what it said.

An **event** is a LogRecord with a code: ``code`` + ``args`` + the human text, riding in the same log stream
(vault: "C - Logs, Events, Diagnostics, Procedures"; "Activity Log — One Stream, Two Channels"). A code is what a
machine counts, debounces and triggers on (a flight-recorder dump on ``jtc.collision``); the text is for a person.
"""

from __future__ import annotations

import logging
import math
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std.header import Header

# WHY in header.meta, not two new fields: the field order is like_keras's cross-process layout, pinned by its frozen
# golden schema hashes and by the C++ views. header.meta is already on the wire (str -> str), so an event crosses a
# process, lands in an MCAP and loads from an old recording with no layout change, and a record without these keys is
# simply a plain log line. The keys are namespaced so they never meet a producer's own meta (origin, units).
EVENT_CODE_KEY = "event.code"
EVENT_ARG_PREFIX = "event.arg."

# lowercase, dotted, snake_case parts, each starting with a letter: "rezero", "jtc.collision", "bt.node_failure".
# WHY fullmatch and no ^/$: `$` also matches before a trailing newline, so "a.b\n" slipped through.
EVENT_CODE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
EVENT_ARG_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# like_keras caps a map field (header.meta) at 32 entries; an event's code + args + the producer's meta must fit.
MAX_META_ENTRIES = 32


def spell_arg(name: str, value: Any) -> str:
    """One event argument as the text that travels: a str as is, a bool ``"true"``/``"false"``, an int in decimal, a
    finite float as ``repr`` (round-trips exactly). Anything else is refused, never ``str()``-ed silently."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"event arg {name!r} must be finite, got {value!r}")
        return repr(float(value))  # WHY float(): numpy's float64 is a float whose repr is 'np.float64(...)'
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:  # a numpy scalar
        return spell_arg(name, value.item())
    raise TypeError(f"event arg {name!r} must be a str, bool, int or float, got {type(value).__name__}: spell it yourself")


def event_meta(code: str, args: Mapping[str, Any] | None = None) -> dict[str, str]:
    """The header.meta entries that make a log record an event: the code and each arg, spelled (`spell_arg`).

    Arg names are identifiers (no dots, not empty). `LogRecord.event` takes args as keywords, so the names ``code``,
    ``message``, ``path``, ``tick``, ``level`` and ``header`` are its own parameters there; to carry an arg with one
    of those names build the record directly: ``LogRecord(header=header.replace(meta=event_meta(code, {"path":
    "a/b"})), path=..., tick=..., level=..., message=...)``."""
    if not isinstance(code, str) or not EVENT_CODE.fullmatch(code):
        raise ValueError(f"event code must be lowercase and dotted, e.g. 'jtc.collision', got {code!r}")
    meta = {EVENT_CODE_KEY: code}
    for name, value in (args or {}).items():
        if not isinstance(name, str) or not EVENT_ARG_NAME.fullmatch(name):
            raise ValueError(f"event arg name must be an identifier (letters, digits, underscore; no dots), got {name!r}")
        meta[EVENT_ARG_PREFIX + name] = spell_arg(name, value)
    return meta


def _whole_number(label: str, value: Any) -> int:
    """`value` as a Python int >= 0; a bool, a float or a negative number is refused."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a whole number, got {value!r}")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{label} must be a whole number, got {value!r}") from None
    if number < 0:
        raise ValueError(f"{label} must be >= 0, got {number}")
    return number


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class LogRecord(Msg):
    """One log line from a running component, as it crosses a process or lands in a recording.

    - `header.stamp`: wall time of the record, seconds since the Unix epoch.
    - `path`: the component that logged, as a dotted path (``"pick_cell.arm.jtc"``).
    - `tick`: that component's step count when it logged, so a line sits next to the step it
      describes even when the wall clock and the step clock disagree (a lockstep replay).
    - `level`: the stdlib `logging` number: 10 debug, 20 info, 30 warning, 40 error, 50 critical.
      ROS's rcl_interfaces/Log uses the same numbers.
    - `message`: the text, already formatted.

    WHY the stdlib numbers, not names: a Python author writes ``self.log.info(...)`` and the record
    keeps exactly what `logging` used, custom levels included; `level_name` spells it back.
    The field order is the cross-process layout (like_keras's codec reads it), so it never changes.
    """

    header: Header
    path: str
    tick: int
    level: int
    message: str

    def __post_init__(self) -> None:
        expect_type("LogRecord.header", self.header, Header)
        set_field(self, "path", str(self.path))
        set_field(self, "tick", _whole_number("LogRecord.tick", self.tick))
        set_field(self, "level", _whole_number("LogRecord.level", self.level))
        set_field(self, "message", str(self.message))

    @classmethod
    def event(cls, code: str, message: str = "", *, path: str, tick: int = 0, level: int = logging.INFO,
              header: Header | None = None, **args: Any) -> LogRecord:
        """A coded event: ``LogRecord.event("rezero", "J14 re-zeroed at -169.85 deg", path="rig.arm", joint=14,
        deg=-169.85)``. `header` defaults to now; its own meta is kept beside the event's entries."""
        header = header or Header.now()
        # WHY drop old event.* keys: a header reused from an earlier event would otherwise leak its stale args
        kept = {key: value for key, value in header.meta.items() if not key.startswith("event.")}
        meta = {**kept, **event_meta(code, args)}
        if len(meta) > MAX_META_ENTRIES:
            raise ValueError(f"event {code!r} needs {len(meta)} header.meta entries ({len(kept)} of the producer's, 1 code, "
                             f"{len(meta) - len(kept) - 1} args) but a map holds at most {MAX_META_ENTRIES}: send fewer args")
        return cls(header=header.replace(meta=meta), path=path, tick=tick, level=level, message=message or code)

    @property
    def code(self) -> str:
        """The event's code; ``""`` for a plain log line."""
        return self.header.meta.get(EVENT_CODE_KEY, "")

    @property
    def args(self) -> dict[str, str]:
        """The event's arguments as they travel (text; ``float(record.args["deg"])`` reads a number back)."""
        prefix = EVENT_ARG_PREFIX
        return {key[len(prefix):]: value for key, value in self.header.meta.items() if key.startswith(prefix)}

    @property
    def is_event(self) -> bool:
        return bool(self.code)

    @property
    def level_name(self) -> str:
        """The stdlib's name for `level`: ``"INFO"``, ``"WARNING"``, ``"Level 25"`` if unnamed."""
        return logging.getLevelName(self.level)
