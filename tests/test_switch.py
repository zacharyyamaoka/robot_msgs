"""SwitchCommand / SwitchState / SwitchSettings (0.35): the on/off messages of robot_drivers' `switch` outside (kinds: light, later
vacuum, air_valve), so a relay-switched part's command and read have a wire layout like_keras records and transports.

Zach, 2026-12-03, on the relay: "the object here is a hardware relay. so its very simple interface just supports on
and off". Moved from driver_iot_relay's LightCommand / LightState unchanged (one name, a bool `on`, a header).
"""

import json
import pickle

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs._core import load_npz, save_npz
from robot_msgs.control import SwitchCommand, SwitchState
from robot_msgs.std import Header

TYPES = (SwitchCommand, SwitchState)


@pytest.mark.parametrize("kind", TYPES)
def test_fields_are_name_on_header(kind) -> None:
    assert tuple(kind.__dataclass_fields__) == ("name", "on", "header")


@pytest.mark.parametrize("kind", TYPES)
def test_one_name_as_a_tuple_and_a_bare_string_is_wrapped(kind) -> None:
    assert kind(name=("lamps",), on=True).name == ("lamps",)
    assert kind(name="lamps", on=False).name == ("lamps",)
    assert kind(name=["lamps"], on=False).name == ("lamps",)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("name", [(), ("a", "b"), ("",), (3,)])
def test_name_must_name_exactly_one_switch(kind, name) -> None:
    with pytest.raises(ValueError, match=f"{kind.__name__}.name must name one switch"):
        kind(name=name, on=True)


@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("on", [1, 0, "on", None, 1.0])
def test_on_must_be_a_bool(kind, on) -> None:
    with pytest.raises(TypeError, match=f"{kind.__name__}.on must be a bool"):
        kind(name=("lamps",), on=on)


@pytest.mark.parametrize("kind", TYPES)
def test_keyword_only_frozen_and_header_defaults(kind) -> None:
    with pytest.raises(TypeError):
        kind(("lamps",), True)  # type: ignore[misc]
    msg = kind(name=("lamps",), on=True)
    assert msg.header == Header()
    with pytest.raises(AttributeError):
        msg.on = False  # type: ignore[misc]


@pytest.mark.parametrize("kind", TYPES)
def test_equality_and_hash(kind) -> None:
    a = kind(name=("lamps",), on=True, header=Header(2.0, "box"))
    b = kind(name="lamps", on=True, header=Header(2.0, "box"))
    assert a == b and hash(a) == hash(b)
    assert a != kind(name=("lamps",), on=False, header=Header(2.0, "box"))


@pytest.mark.parametrize("kind", TYPES)
def test_round_trip_repr_json_npz_pickle(kind, tmp_path) -> None:
    msg = kind(name=("lamps",), on=True, header=Header(1_761_600_000.0, "hyper_box"))
    assert repr(msg).startswith(f"{kind.__name__}(") and "lamps" in repr(msg)
    wire = json.loads(json.dumps(msg.to_dict()))
    assert wire["_type"] == f"control/{kind.__name__}"
    assert wire["on"] is True
    assert kind.from_dict(wire) == msg
    assert from_dict(to_dict(msg)) == msg
    save_npz(msg, tmp_path / "switch.npz")
    assert load_npz(tmp_path / "switch.npz") == msg
    assert pickle.loads(pickle.dumps(msg)) == msg


def test_a_state_is_not_a_command() -> None:
    assert SwitchState(name=("lamps",), on=True) != SwitchCommand(name=("lamps",), on=True)


# ── SwitchSettings: the dead-man watchdog, a robot_msgs message as ServoSettings is (a wire layout for the
#    settings / configure ports and a D1 codec sample) ──


def test_settings_fields_are_watchdog_then_header() -> None:
    from robot_msgs.control import SwitchSettings

    assert tuple(SwitchSettings.__dataclass_fields__) == ("watchdog_timeout", "header")
    assert SwitchSettings().watchdog_timeout is None  # unsupported (a read) / leave as is (a configure)


@pytest.mark.parametrize("value", [0, 0.0, 10, 2.5])
def test_settings_watchdog_is_seconds_and_zero_means_latched(value) -> None:
    from robot_msgs.control import SwitchSettings

    settings = SwitchSettings(watchdog_timeout=value)
    assert settings.watchdog_timeout == float(value) and type(settings.watchdog_timeout) is float


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_settings_watchdog_must_be_finite_and_not_negative(value) -> None:
    from robot_msgs.control import SwitchSettings

    with pytest.raises(ValueError, match="SwitchSettings.watchdog_timeout must be finite and >= 0"):
        SwitchSettings(watchdog_timeout=value)


def test_settings_watchdog_refuses_a_bool() -> None:
    from robot_msgs.control import SwitchSettings

    with pytest.raises(TypeError, match="SwitchSettings.watchdog_timeout is a number"):
        SwitchSettings(watchdog_timeout=True)


def test_settings_round_trip(tmp_path) -> None:
    from robot_msgs.control import SwitchSettings

    settings = SwitchSettings(watchdog_timeout=10.0, header=Header(1.0, "lamps"))
    assert SwitchSettings.from_dict(json.loads(json.dumps(settings.to_dict()))) == settings
    save_npz(settings, tmp_path / "settings.npz")
    assert load_npz(tmp_path / "settings.npz") == settings
    assert pickle.loads(pickle.dumps(settings)) == settings
