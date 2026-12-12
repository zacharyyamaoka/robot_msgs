"""LifecycleRequest — ask for one lifecycle transition of a component, or one verb of a lifecycle manager, by message.

Zach, 2026-12-12 (like_keras reports/component-lifecycle-proposals-2026-12-12.html, proposal 4, "lifecycle as
ports"): a behaviour tree, or any upstream component, asks for a transition by sending a message; a bridge component
applies it through like_keras A88's own verbs (`deployment.lifecycle.set`, a manager's startup / pause / resume /
reset / shutdown). An adapter over A88, never a second lifecycle.

Prior art, folded into one small record: ROS 2 ``lifecycle_msgs/srv/ChangeState`` (one node, one transition) and Nav2
``nav2_msgs/srv/ManageLifecycleNodes`` (one manager, one command).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from robot_msgs._core import set_field
from robot_msgs.interaction.user_request import UserRequest, non_empty

# WHY StrEnum (the 0.41 ComponentStatus convention; Zach, 2026-12-12: "you should be using an enum"): a typo fails at
# import, an editor completes the names, and a member IS its str, so the wire carries the plain word. The message
# stores the plain word; a member or its word may be given.


class LifecycleTransition(StrEnum):
    """What one component may be asked: like_keras A88's transitions (``like_keras.managed.TRANSITIONS``, ROS 2's)."""

    CONFIGURE = "configure"
    ACTIVATE = "activate"
    DEACTIVATE = "deactivate"
    CLEANUP = "cleanup"
    SHUTDOWN = "shutdown"


class ManagerVerb(StrEnum):
    """What a lifecycle manager may be asked: like_keras A88's manager verbs (``like_keras.managed.MANAGER_VERBS``,
    Nav2's lifecycle_manager)."""

    STARTUP = "startup"
    PAUSE = "pause"
    RESUME = "resume"
    RESET = "reset"
    SHUTDOWN = "shutdown"


class LifecycleKind(StrEnum):
    """Who `target` names: one component (its dotted path) or a lifecycle manager (its name)."""

    COMPONENT = "component"
    MANAGER = "manager"


TRANSITIONS = tuple(transition.value for transition in LifecycleTransition)
MANAGER_VERBS = tuple(verb.value for verb in ManagerVerb)
KINDS = tuple(kind.value for kind in LifecycleKind)

VERBS = {"component": TRANSITIONS, "manager": MANAGER_VERBS}


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class LifecycleRequest(UserRequest):
    """One lifecycle request on the robot's request stream.

    - `kind`: one of `KINDS`; ``"component"`` by default.
    - `target`: the component's dotted path as like_keras names it (``"cell.arm.j1"``), or the manager's name
      (``"vision"``).
    - `verb`: one of `TRANSITIONS` for a component, one of `MANAGER_VERBS` for a manager; byte-identical to A88's
      strings, never case-folded.
    - `request_id`, `source`, `text`: the request stream's (`UserRequest`): who asked, and the id every answer echoes.

    The answer is the request stream's own `interaction.UserResponse` (``done`` or ``refused``, matched by
    `request_id`; the state reached, a `std.Lifecycle` word, in ``header.meta``). WHY no reply type of its own: robot_msgs already has one
    request -> answer convention (like_keras A59's ``utility_request`` / ``utility_response``, A74's ``lk call``
    matching by `request_id`), and a lifecycle answer is done or refused plus a state, which UserResponse carries.
    ComponentStatus does not fit: it has no request id and holds one component, where a manager's answer holds several.
    WHY a UserRequest subclass: the same id, source and raw words every other request carries, so one stream, one
    permission check and one `lk call` serve it.
    """

    kind: str = LifecycleKind.COMPONENT.value
    target: str
    verb: str

    def __post_init__(self) -> None:
        super().__post_init__()
        kind = _word(self.kind)
        if kind not in KINDS:
            raise ValueError(f"LifecycleRequest.kind must be one of {KINDS}, got {kind!r}")
        set_field(self, "kind", kind)
        set_field(self, "target", non_empty("LifecycleRequest.target", self.target))
        verb = _word(self.verb)
        if verb not in VERBS[kind]:
            other = "manager" if kind == "component" else "component"
            hint = f" ({verb!r} is a {other} verb: kind={other!r})" if verb in VERBS[other] else ""
            raise ValueError(f"LifecycleRequest.verb for a {kind} must be one of {VERBS[kind]}, got {verb!r}{hint}")
        set_field(self, "verb", verb)


def _word(value: object) -> str:
    """The plain word of a StrEnum member, or `value` as a str."""
    return value.value if isinstance(value, StrEnum) else str(value)
