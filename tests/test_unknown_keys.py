"""`from_dict` refuses keys that are not fields, unless the caller says what to do with them.

WHY (Zach: "render stored properties truthfully, never silently normalise or drop"): a renamed or
misspelt key in stored data (an Episode, a recording, a JSON config) used to vanish and the field
read its default, with no error. Proposal P5 of the vault note "Versioned Deployments - Living
With Many Versions, 5 Proposals (2026-11-29)".
"""

from __future__ import annotations

import json
import pickle

import pytest

import robot_msgs
from robot_msgs import UnknownFieldsError, from_dict, unknown_fields
from robot_msgs.control import ServoState
from robot_msgs.std import Header


def _renamed() -> dict:
    data = ServoState(name=("a",), position=[1.0], velocity=[2.0]).to_dict()
    data["vel"] = data.pop("velocity")
    return data


def test_an_unknown_key_is_refused_by_name():
    with pytest.raises(UnknownFieldsError) as caught:
        ServoState.from_dict(_renamed())
    error = caught.value
    assert error.keys == ("vel",)
    assert error.type_name == ServoState.type_name
    message = str(error)
    assert "'vel'" in message and "control/ServoState" in message
    assert "velocity" in message  # the known fields are listed
    assert "unknown='keep'" in message and "unknown='drop'" in message


def test_the_refusal_is_a_value_error_so_old_except_clauses_still_catch_it():
    with pytest.raises(ValueError):
        from_dict(_renamed())


def test_a_nested_message_is_checked_too_and_the_error_names_where():
    data = ServoState(name=("a",), position=[1.0], header=Header(stamp=1.0)).to_dict()
    data["header"]["stmp"] = 2.0
    with pytest.raises(UnknownFieldsError) as caught:
        from_dict(data)
    assert caught.value.keys == ("stmp",)
    assert caught.value.type_name == Header.type_name
    assert "header" in str(caught.value)


def test_drop_is_the_old_behaviour_made_explicit():
    msg = ServoState.from_dict(_renamed(), unknown="drop")
    assert msg.velocity is None
    assert unknown_fields(msg) == {}


def test_keep_preserves_unknown_keys_inspectably_and_round_trips_them():
    msg = ServoState.from_dict(_renamed(), unknown="keep")
    assert msg.velocity is None
    assert list(unknown_fields(msg)) == ["vel"]
    assert unknown_fields(msg)["vel"].tolist() == [2.0]  # arrays decode as arrays
    again = msg.to_dict()
    assert again == {**_renamed(), "velocity": None}  # re-saving a newer file loses nothing
    assert from_dict(again, unknown="keep") == msg
    assert pickle.loads(pickle.dumps(msg)).to_dict() == again


def test_keep_reaches_nested_messages():
    data = ServoState(name=("a",), position=[1.0], header=Header(stamp=1.0)).to_dict()
    data["header"]["stmp"] = 2.0
    msg = from_dict(data, unknown="keep")
    assert dict(unknown_fields(msg.header)) == {"stmp": 2.0}
    assert unknown_fields(msg) == {}


def test_unknown_policy_sets_the_default_for_a_block_and_an_argument_still_wins():
    with robot_msgs.unknown_policy("drop"):
        assert from_dict(_renamed()).velocity is None
        with pytest.raises(UnknownFieldsError):
            from_dict(_renamed(), unknown="error")
    with pytest.raises(UnknownFieldsError):
        from_dict(_renamed())


def test_a_bad_policy_is_refused():
    with pytest.raises(ValueError, match="unknown="):
        from_dict(_renamed(), unknown="ignore")


def test_known_data_still_round_trips_with_no_unknown_fields():
    msg = ServoState(name=("a",), position=[1.0], velocity=[2.0])
    assert ServoState.from_dict(msg.to_dict()) == msg
    assert unknown_fields(msg) == {}


@pytest.mark.parametrize("suffix", [".json", ".npz"])
def test_storage_readers_refuse_by_default_and_take_the_option(tmp_path, suffix):
    path = tmp_path / f"state{suffix}"
    ServoState(name=("a",), position=[1.0], velocity=[2.0]).save(path)
    if suffix == ".json":
        tree = json.loads(path.read_text())
        tree["vel"] = tree.pop("velocity")
        path.write_text(json.dumps(tree))
    else:
        import numpy as np

        with np.load(path) as archive:
            files = {k: archive[k] for k in archive.files}
        tree = json.loads(str(files["__msg__"]))
        tree["vel"] = tree.pop("velocity")
        files["__msg__"] = np.array(json.dumps(tree))
        np.savez(path, **files)
    with pytest.raises(UnknownFieldsError):
        ServoState.load(path)
    with pytest.raises(UnknownFieldsError):
        robot_msgs.load(path)
    assert ServoState.load(path, unknown="drop").velocity is None
    assert unknown_fields(robot_msgs.load(path, unknown="keep"))["vel"].tolist() == [2.0]
    if suffix == ".npz":
        with pytest.raises(UnknownFieldsError):
            robot_msgs.load_npz(path)
        assert robot_msgs.load_npz(path, unknown="drop").velocity is None


def test_bundles_pass_the_option_to_every_member(tmp_path):
    path = tmp_path / "bundle.json"
    robot_msgs.save({"s": ServoState(name=("a",), position=[1.0], velocity=[2.0])}, path)
    tree = json.loads(path.read_text())
    member = tree["items"]["s"]
    member["vel"] = member.pop("velocity")
    path.write_text(json.dumps(tree))
    with pytest.raises(UnknownFieldsError):
        robot_msgs.load(path)
    assert unknown_fields(robot_msgs.load(path, unknown="keep")["s"])["vel"].tolist() == [2.0]


def test_messages_decoded_inside_a_constructor_inherit_the_callers_policy():
    """`Tolerances` groups (and `Condition.record` lists) are decoded in `__post_init__`, which has
    no `unknown=` argument; they follow the outermost `from_dict` call's policy."""
    from robot_msgs.compare import JointTolerance, Tolerances

    data = Tolerances(path=(JointTolerance(name="j1", position=0.1),)).to_dict()
    data["path"][0]["positon"] = data["path"][0].pop("position")
    with pytest.raises(UnknownFieldsError) as caught:
        from_dict(data)
    assert caught.value.keys == ("positon",)
    assert from_dict(data, unknown="drop").path[0].position == 0.0
    kept = from_dict(data, unknown="keep")
    assert dict(unknown_fields(kept.path[0])) == {"positon": 0.1}
