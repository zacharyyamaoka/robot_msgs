"""JointPhysics (0.34): a joint model's physical parameters, the settings of robot_models' inner `joint_model` contract.

robot_models PEP 0013 step 2: today's `robot_models.interfaces.joint_model.JointModelSettings` moves here unchanged
(same fields, units in the names, same None rule), so a joint model's `physics` port has a wire layout and like_keras'
DataRecorder records it, as ServoSettings did for a servo's settings (0.27).
"""

import json
import math

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs._core import load_npz, save_npz
from robot_msgs.control import JointPhysics
from robot_msgs.std import Header

FIELDS = ("inertia_kg_m2", "damping_nm_s_rad", "coulomb_nm", "gravity_nm", "gravity_bottom_rad", "armature_kg_m2")


def make_joint_physics() -> JointPhysics:
    return JointPhysics(inertia_kg_m2=0.02, damping_nm_s_rad=0.05, coulomb_nm=0.1, gravity_nm=1.5,
                        gravity_bottom_rad=-math.pi / 2, armature_kg_m2=0.001, header=Header(3.0, "hinge"))


def test_fields_are_joint_model_settings_fields_in_order_then_the_header() -> None:
    assert tuple(JointPhysics.__dataclass_fields__) == (*FIELDS, "header")


def test_every_field_defaults_to_none_meaning_unsupported_or_leave_as_is() -> None:
    blank = JointPhysics()
    assert all(getattr(blank, name) is None for name in FIELDS)
    assert blank.header == Header()


def test_values_are_kept_as_floats() -> None:
    physics = JointPhysics(inertia_kg_m2=1, damping_nm_s_rad=0, coulomb_nm=2, gravity_nm=0, gravity_bottom_rad=-3)
    assert physics.inertia_kg_m2 == 1.0 and type(physics.inertia_kg_m2) is float
    assert physics.gravity_bottom_rad == -3.0 and type(physics.gravity_bottom_rad) is float
    assert physics.damping_nm_s_rad == 0.0 and physics.gravity_nm == 0.0


@pytest.mark.parametrize("name", FIELDS)
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_value_is_refused(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"JointPhysics.{name} must be finite"):
        JointPhysics(**{name: value})


@pytest.mark.parametrize("name", FIELDS)
def test_a_bool_is_refused(name: str) -> None:
    with pytest.raises(TypeError, match=f"JointPhysics.{name} is a number"):
        JointPhysics(**{name: True})


@pytest.mark.parametrize("value", [0.0, -0.01])
def test_inertia_must_be_positive(value: float) -> None:
    with pytest.raises(ValueError, match="JointPhysics.inertia_kg_m2 must be finite and > 0"):
        JointPhysics(inertia_kg_m2=value)


@pytest.mark.parametrize("name", ["damping_nm_s_rad", "coulomb_nm", "gravity_nm", "armature_kg_m2"])
def test_magnitudes_must_not_be_negative(name: str) -> None:
    with pytest.raises(ValueError, match=f"JointPhysics.{name} must be >= 0"):
        JointPhysics(**{name: -0.1})


def test_the_gravity_bottom_is_an_angle_of_either_sign() -> None:
    assert JointPhysics(gravity_bottom_rad=-1.2).gravity_bottom_rad == -1.2
    assert JointPhysics(gravity_bottom_rad=2.0).gravity_bottom_rad == 2.0


def test_it_is_keyword_only_and_frozen() -> None:
    with pytest.raises(TypeError):
        JointPhysics(0.02)  # type: ignore[misc]
    physics = make_joint_physics()
    with pytest.raises(AttributeError):
        physics.inertia_kg_m2 = 0.5  # type: ignore[misc]


def test_round_trip_through_dict_json_and_npz(tmp_path) -> None:
    physics = make_joint_physics()
    wire = json.loads(json.dumps(physics.to_dict()))
    assert wire["_type"] == physics.type_name
    assert JointPhysics.from_dict(wire) == physics
    assert from_dict(to_dict(physics)) == physics
    save_npz(physics, tmp_path / "physics.npz")
    assert load_npz(tmp_path / "physics.npz") == physics
    blank = JointPhysics()
    assert from_dict(to_dict(blank)) == blank


def test_robot_models_joint_model_settings_fields_match() -> None:
    """The source of the move: if robot_models is importable, its JointModelSettings has exactly these fields."""
    joint_model = pytest.importorskip("robot_models.interfaces.joint_model")
    settings = getattr(joint_model, "JointModelSettings", None)
    if settings is None or settings is JointPhysics:
        pytest.skip("robot_models already re-exports JointPhysics")
    assert tuple(settings.__dataclass_fields__) == FIELDS
