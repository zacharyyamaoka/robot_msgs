"""LifecycleRequest (0.42): ask for one lifecycle transition of a component, or one verb of a lifecycle manager, by
sending a message (ROS 2 lifecycle_msgs/ChangeState + Nav2 nav2_msgs/ManageLifecycleNodes in one small record).

Zach, 2026-12-12 (like_keras reports/component-lifecycle-proposals-2026-12-12.html, proposal 4): lifecycle as ports,
an adapter over like_keras A88's verbs, never a second lifecycle. The answer is the request stream's own
`interaction.UserResponse`, matched by `request_id`.
"""

import pytest

from robot_msgs import from_dict, message_types, to_dict
from robot_msgs.interaction import UserRequest
from robot_msgs.std import Header, LifecycleRequest
from robot_msgs.std.lifecycle_request import KINDS, MANAGER_VERBS, TRANSITIONS


def request(**fields):
    base = {"header": Header(1.0), "request_id": "r1", "source": "pick_tree", "text": ""}
    return LifecycleRequest(**{**base, **fields})


def test_the_vocabularies_are_like_keras_a88s_byte_for_byte():
    assert TRANSITIONS == ("configure", "activate", "deactivate", "cleanup", "shutdown")  # like_keras.managed
    assert MANAGER_VERBS == ("startup", "pause", "resume", "reset", "shutdown")  # like_keras.managed (Nav2)
    assert KINDS == ("component", "manager")


def test_the_registry_name_is_std_lifecycle_request():
    assert LifecycleRequest.type_name == "std/LifecycleRequest"
    assert message_types()["std/LifecycleRequest"] is LifecycleRequest


def test_a_component_transition_is_the_default_kind():
    asked = request(target="cell.arm.j1", verb="deactivate")
    assert (asked.kind, asked.target, asked.verb, asked.request_id) == ("component", "cell.arm.j1", "deactivate", "r1")


def test_a_manager_verb_names_the_manager():
    asked = request(kind="manager", target="vision", verb="pause")
    assert (asked.kind, asked.target, asked.verb) == ("manager", "vision", "pause")


def test_it_is_a_request_on_the_one_request_stream():
    """A UserRequest: request_id, source and text, so `lk call` and a UserResponse match it by id (like_keras A74)."""
    assert isinstance(request(target="j1", verb="activate"), UserRequest)


@pytest.mark.parametrize("fields", [
    {"target": "j1", "verb": "pause"},  # a manager verb asked of a component
    {"target": "j1", "verb": "startup", "kind": "component"},
    {"kind": "manager", "target": "vision", "verb": "deactivate"},  # a transition asked of a manager
    {"target": "j1", "verb": "Activate"},  # byte-identical, never case-folded
    {"target": "j1", "verb": "on_activate"},  # the ROS spelling is not A88's
    {"kind": "node", "target": "j1", "verb": "activate"},
    {"target": "", "verb": "activate"},
    {"target": "  ", "verb": "activate"},
    {"target": "j1", "verb": "activate", "request_id": ""},
])
def test_anything_outside_the_vocabulary_is_refused(fields):
    with pytest.raises(ValueError):
        request(**fields)


def test_shutdown_is_both_a_transition_and_a_manager_verb():
    assert request(target="j1", verb="shutdown").kind == "component"
    assert request(kind="manager", target="vision", verb="shutdown").kind == "manager"


def test_round_trips_like_every_message():
    for asked in (request(target="cell.arm.j1", verb="cleanup"), request(kind="manager", target="vision", verb="reset")):
        assert from_dict(to_dict(asked)) == asked
        assert to_dict(asked)["_type"] == "std/LifecycleRequest"
