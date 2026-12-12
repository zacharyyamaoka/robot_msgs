"""ComponentStatus — where one component is in its three-level state machine: lifecycle, mode, activity.

Zach, Daily Note 2026-12-12 ("Heirarical state machine"): "Lifecycle outer / mode/readiness / Activity ... activity
levels are within each mode ... for now I think we can emit via a single port, but we can really easily just split
things out into seperate things later if we need ... at any moment we can basically know exactly where it is".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.std.diagnostic_record import MODES, Mode
from robot_msgs.std.header import Header

# WHY StrEnum (Zach, 2026-12-12: "isntead of using like a string for "running" I feel you should be using an enum?"):
# a typo fails at import, an editor completes the names, and a member IS its str, so the wire, recordings and every
# reader comparing with "running" are unchanged. The message stores the plain word.


class Lifecycle(StrEnum):
    """The outer level, what the runtime does TO the component: ROS 2 managed-node states (like_keras A88)."""

    UNCONFIGURED = "unconfigured"
    INACTIVE = "inactive"
    ACTIVE = "active"
    FINALIZED = "finalized"
    ERROR_PROCESSING = "error_processing"


class Activity(StrEnum):
    """The inner level, what it is doing inside ``operational``: BehaviorTree.CPP's NodeStatus, lower case, so a tree
    leaf that calls a component reads the answer as is. A failed activity (a missed grasp) is not a faulted part."""

    IDLE = "idle"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


LIFECYCLES = tuple(state.value for state in Lifecycle)
ACTIVITIES = tuple(state.value for state in Activity)

# the same spelling as a LogRecord event code ("homing.j2", "jtc.collision"), so the event a component logs and the
# activity it reports are one vocabulary
_CODE = re.compile(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*")
_LEAF = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class ComponentStatus(Msg):
    """One component's place in its hierarchical state machine, outer to inner: the value a component HOLDS (0.43).

    Zach, 2026-12-12: "ok lifecycle, mode, activity, dx each get their own port", and then "if each of them fire lazy,
    than internally we can hold a component status which is just like a type that kinda hodls the current value for
    each of thoose things... (so no need to depreciate)". A component publishes `lifecycle` and `mode` (one word each)
    and `activity` (`ActivityStatus`) on their own ports, each when it changes; this is what they add up to, held by
    the component (robot_components' `RobotComponent.status`) and rebuilt by a viewer from the three streams.

    - `lifecycle`: one of `LIFECYCLES` (like_keras's, the deployment drives it).
    - `mode`: one of robot_msgs std ``MODES``, readiness (the component's own SCXML machine, robot_state_machine).
    - `leaf`: the machine's state inside that mode (``"faulted"`` in ``maintenance``), "" when it has none.
    - `activity`: one of `ACTIVITIES`. ``idle`` / ``running`` only inside ``operational``; a ``succeeded`` or
      ``failed`` may outlive it (the failure that sent the part to maintenance stays readable).
    - `code` + `message`: the detail a component adds about what it is uniquely doing, a dotted lowercase code
      (``"homing.j2"``, a LogRecord event code) and one sentence for a person. Fixed header, free detail: the
      DiagnosticRecord pattern.
    - key values: ``header.meta`` (str -> str), read back as `values`.

    WHY one message, not three ports (Zach 12-12): one stamp, one read tells exactly where the component is; split
    it later if a reader needs only one level. WHY flat scalars: it crosses a process as one fixed struct.
    The field order is the cross-process layout, so it never changes.
    """

    header: Header
    path: str
    lifecycle: str = "unconfigured"
    mode: str = "initialization"
    leaf: str = ""
    activity: str = "idle"
    code: str = ""
    message: str = ""

    def __post_init__(self) -> None:
        expect_type("ComponentStatus.header", self.header, Header)
        set_field(self, "path", str(self.path))
        for name, allowed in (("lifecycle", LIFECYCLES), ("mode", MODES), ("activity", ACTIVITIES)):
            value = getattr(self, name)
            value = value.value if isinstance(value, StrEnum) else str(value)
            if value not in allowed:
                raise ValueError(f"ComponentStatus.{name} must be one of {allowed}, got {value!r}")
            set_field(self, name, value)
        leaf = str(self.leaf)
        if leaf and not _LEAF.fullmatch(leaf):
            raise ValueError(f"ComponentStatus.leaf {leaf!r} is one snake_case state name, without its mode")
        set_field(self, "leaf", leaf)
        if self.activity == Activity.RUNNING and self.mode != Mode.OPERATIONAL:
            raise ValueError(f"ComponentStatus.activity 'running' only lives inside mode 'operational', got {self.mode!r}")
        code = str(self.code)
        if code and not _CODE.fullmatch(code):
            raise ValueError(f"ComponentStatus.code {code!r} is a dotted lowercase code, like 'homing.j2'")
        set_field(self, "code", code)
        set_field(self, "message", str(self.message))

    @property
    def values(self) -> dict[str, str]:
        """The component's key values (``header.meta``)."""
        return dict(self.header.meta)

    @property
    def where(self) -> str:
        """The whole path, outer to inner: ``"active / operational.ready / running homing.j2"``."""
        mode = f"{self.mode}.{self.leaf}" if self.leaf else self.mode
        activity = f"{self.activity} {self.code}" if self.code else self.activity
        return f"{self.lifecycle} / {mode} / {activity}"
