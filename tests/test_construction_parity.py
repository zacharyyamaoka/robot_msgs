"""Building a message behaves exactly as it did before construction was made cheaper (0.33.0).

`fixtures/construction_parity.json` was written by robot_msgs 0.32.0 (55da777): repr, to_dict JSON,
pickle and ROS CDR bytes, equality and hash agreement, array dtypes and flags, which mutations raise
what, which inputs raise which validation error, and which inputs are kept as views. See
`construction_cases.py` for the sweep and how to regenerate it.
"""

from __future__ import annotations

import copy
import json

import construction_cases as sweep
import pytest

RECORDED = json.loads(sweep.FIXTURE.read_text())
FIXTURE = RECORDED["cases"]
UNSTABLE = "<unstable across hash seeds>"
# WHY: pickle and CDR bytes, array reprs, signatures and built-in error texts also depend on
# Python, numpy and rosbags. Where those differ from the fixture's (CI's 3.11 and 3.13), only what
# robot_msgs alone decides is compared; on the fixture's own environment, everything is.
SAME_ENVIRONMENT = RECORDED["environment"] == sweep.environment()
ENVIRONMENT_BOUND = {
    "pickle",
    "pickle_pair",
    "cdr",
    "repr",
    "signature",
    "json",
    "error",
    "setitem",
    "inplace_add",
    "setattr",
    "delattr",
}
BUILDERS = sweep.cases()
EXAMPLES = {
    f"catalog/{index:03d}/{type(example).__name__}": example
    for index, example in enumerate(sweep.catalog_examples())
}


def _same(expected, actual, where: str = "") -> None:
    if expected == UNSTABLE:
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() == actual.keys(), where
        for key in expected:
            if not SAME_ENVIRONMENT and key in ENVIRONMENT_BOUND:
                if key in ("error", "setitem", "inplace_add", "setattr", "delattr"):
                    # the exception type is robot_msgs' call even where its text is not
                    assert (expected[key] is None) == (actual[key] is None), f"{where}.{key}"
                    if expected[key] is not None:
                        assert expected[key][0] == actual[key][0], f"{where}.{key}"
                continue
            _same(expected[key], actual[key], f"{where}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), where
        for index, (a, b) in enumerate(zip(expected, actual, strict=True)):
            _same(a, b, f"{where}[{index}]")
        return
    assert actual == expected, where


def test_the_fixture_was_written_where_its_bytes_can_be_compared():
    # Not a failure elsewhere: it names what is compared loosely on this interpreter.
    if not SAME_ENVIRONMENT:
        pytest.skip(f"fixture from {RECORDED['environment']}, running {sweep.environment()}")


def test_the_fixture_covers_every_sweep_case_and_catalogue_example():
    recorded = set(FIXTURE) - {"input_sharing"}
    assert recorded == set(BUILDERS) | set(EXAMPLES)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_sweep_case_matches_0_32(name):
    actual = sweep.observe(BUILDERS[name])
    if "error" not in actual:
        actual["sharing"] = sweep.sharing(BUILDERS[name])
    _same(FIXTURE[name], actual, name)


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_catalogue_example_matches_0_32(name):
    example = EXAMPLES[name]
    _same(FIXTURE[name], sweep.observe(lambda: copy.deepcopy(example)), name)


def test_inputs_are_kept_or_copied_as_in_0_32():
    _same(FIXTURE["input_sharing"], sweep.input_sharing(), "input_sharing")


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_every_array_a_message_holds_is_read_only(name):
    record = FIXTURE[name]
    if "error" in record:
        return
    for array in sweep.observe(BUILDERS[name])["arrays"]:
        assert array["writeable"] is False, (name, array["path"])
        if array["setitem"] is not None:
            assert array["setitem"][0] == "ValueError", (name, array["path"])


def test_a_dataclass_subclass_of_joint_state_normalises_through_the_same_path():
    # JointState writes its own __init__; a dataclass subclass's generated one calls __post_init__.
    from dataclasses import dataclass

    import numpy as np
    import pytest

    from robot_msgs.sensor import JointState

    @dataclass(frozen=True, eq=False, repr=False, kw_only=True)
    class Labelled(JointState):
        label: str = ""

    sub = Labelled(name=["a", "b"], position=(1, 2), velocity=np.zeros(2), label="x")
    base = JointState(name=["a", "b"], position=(1, 2), velocity=np.zeros(2))
    assert sub.name == base.name and sub.label == "x"
    for field_name in ("position", "velocity"):
        mine, theirs = getattr(sub, field_name), getattr(base, field_name)
        assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs)
        assert not mine.flags.writeable
    assert list(vars(sub)) == ["name", "position", "velocity", "effort", "header", "label"]
    with pytest.raises(ValueError, match="duplicate names: \\['a'\\]"):
        Labelled(name=["a", "a"], position=[1.0, 2.0])
