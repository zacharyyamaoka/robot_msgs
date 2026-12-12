"""0.37: "Settings" becomes "Config" (CameraConfig, ServoConfig, SwitchConfig, CanBusConfig), and a camera's config says
which of its streams run (color_enabled / depth_enabled).

Zach, 2026-12-11: "For robot messages ... right now you've introduced this term of settings. Can we maybe get rid of
settings though? I think settings are just configuration." And on switching a stream: a switched-off stream is a declared
port that sends nothing; current_config says it is off; set_config turns it back on.

0.37 kept the old Python names as deprecated aliases until every user was swept; 0.38 drops them. The old registry
names ("sensor/CameraSettings") stay for good: recordings and MCAP files on disk carry them, and that is data.
"""

from __future__ import annotations

import json

import pytest

RENAMES = [
    ("robot_msgs.sensor", "CameraSettings", "CameraConfig", "sensor"),
    ("robot_msgs.control", "ServoSettings", "ServoConfig", "control"),
    ("robot_msgs.control", "SwitchSettings", "SwitchConfig", "control"),
    ("robot_msgs.control", "CanBusSettings", "CanBusConfig", "control"),
]
STILL_ALIASED = {"ServoSettings", "CanBusSettings"}
"""Python aliases kept until driver_moteus is swept (0.39.1); the module paths are gone either way."""

OLD_MODULES = [
    ("robot_msgs.sensor.camera_settings", "CameraSettings", "robot_msgs.sensor.camera_config", "CameraConfig"),
    ("robot_msgs.control.servo_settings", "ServoSettings", "robot_msgs.control.servo_config", "ServoConfig"),
    ("robot_msgs.control.can_bus_settings", "CanBusSettings", "robot_msgs.control.can_bus_config", "CanBusConfig"),
]


def _get(module: str, name: str):
    import importlib

    return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize(("module", "old", "new", "domain"), RENAMES, ids=[r[2] for r in RENAMES])
def test_the_new_name_is_the_class_and_the_old_python_name_is_gone(module, old, new, domain):
    import importlib

    cls = _get(module, new)
    assert cls.__name__ == new
    assert cls.type_name == f"{domain}/{new}"
    if old in STILL_ALIASED:  # 0.39.1: driver_moteus still imports these; the same class, never a second one
        assert _get(module, old) is cls
    else:
        assert not hasattr(importlib.import_module(module), old)  # 0.38: the Python alias is gone, the wire name is not


@pytest.mark.parametrize(("module", "old", "new", "domain"), RENAMES, ids=[r[2] for r in RENAMES])
def test_the_old_registry_name_still_decodes(module, old, new, domain):
    from robot_msgs import from_dict

    cls = _get(module, new)
    wire = cls().to_dict()
    assert wire["_type"] == f"{domain}/{new}"
    wire["_type"] = f"{domain}/{old}"  # a recording or a peer written before 0.37
    assert type(from_dict(wire)) is cls


@pytest.mark.parametrize(("module", "old", "new", "domain"), RENAMES, ids=[r[2] for r in RENAMES])
def test_the_like_keras_catalogue_resolves_both_names_to_one_class(module, old, new, domain):
    from robot_msgs._like_keras import catalogue

    types = catalogue()["types"]()
    assert types[f"{domain}/{new}"] is types[f"{domain}/{old}"] is _get(module, new)


def test_message_types_lists_only_the_new_names():
    from robot_msgs import message_types

    names = set(message_types())
    for _, old, new, domain in RENAMES:
        assert f"{domain}/{new}" in names and f"{domain}/{old}" not in names


@pytest.mark.parametrize(("old_module", "old", "new_module", "new"), OLD_MODULES, ids=[r[3] for r in OLD_MODULES])
def test_the_old_module_paths_are_gone(old_module, old, new_module, new):
    import importlib

    assert _get(new_module, new).__name__ == new
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old_module)


def test_a_saved_message_under_the_old_name_loads(tmp_path):
    from robot_msgs.sensor import CameraConfig

    path = tmp_path / "camera.json"
    wire = CameraConfig(gain=2.0).to_dict()
    wire["_type"] = "sensor/CameraSettings"
    path.write_text(json.dumps(wire))
    assert CameraConfig.load(path) == CameraConfig(gain=2.0)


# ── the stream switches ───────────────────────────────────────────────────────────────────────────────────────────────


def test_camera_config_has_stream_switches_before_the_header():
    from robot_msgs.sensor import CameraConfig

    names = tuple(CameraConfig.__dataclass_fields__)
    assert names[-3:] == ("color_enabled", "depth_enabled", "header")
    blank = CameraConfig()
    assert blank.color_enabled is None and blank.depth_enabled is None  # not set / not known, as every other field


@pytest.mark.parametrize("name", ["color_enabled", "depth_enabled"])
def test_a_stream_switch_is_a_bool(name):
    from robot_msgs.sensor import CameraConfig

    assert getattr(CameraConfig(**{name: False}), name) is False
    with pytest.raises(TypeError, match=f"CameraConfig.{name} must be a bool or None"):
        CameraConfig(**{name: 1})


def test_a_stream_switch_round_trips():
    from robot_msgs import from_dict
    from robot_msgs.sensor import CameraConfig

    config = CameraConfig(exposure_time=0.01, depth_enabled=False, color_enabled=True)
    assert from_dict(json.loads(json.dumps(config.to_dict()))) == config


def test_a_recording_without_the_switches_still_decodes():
    from robot_msgs import from_dict
    from robot_msgs.sensor import CameraConfig

    wire = CameraConfig(gain=1.0).to_dict()
    del wire["color_enabled"], wire["depth_enabled"]
    assert from_dict(wire) == CameraConfig(gain=1.0)
