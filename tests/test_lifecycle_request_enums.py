"""LifecycleRequest's vocabularies as StrEnums (the 0.41 ComponentStatus convention): a member is its word."""

from robot_msgs import from_dict, to_dict
from robot_msgs.std import Header, LifecycleKind, LifecycleRequest, LifecycleTransition, ManagerVerb
from robot_msgs.std.lifecycle_request import KINDS, MANAGER_VERBS, TRANSITIONS


def test_the_tuples_are_the_enums_words():
    assert TRANSITIONS == tuple(LifecycleTransition) and MANAGER_VERBS == tuple(ManagerVerb)
    assert KINDS == tuple(LifecycleKind)


def test_a_member_is_stored_as_its_plain_word():
    asked = LifecycleRequest(header=Header(1.0), request_id="r", source="tree", text="", kind=LifecycleKind.MANAGER,
                             target="vision", verb=ManagerVerb.PAUSE)
    assert type(asked.kind) is str and type(asked.verb) is str
    assert (asked.kind, asked.verb) == ("manager", "pause") == (LifecycleKind.MANAGER, ManagerVerb.PAUSE)
    assert from_dict(to_dict(asked)) == asked
