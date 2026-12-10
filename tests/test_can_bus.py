"""CanBusStatus and CanBusSettings (0.31): what a CAN / CAN-FD adapter reports about its bus, and the bus settings it takes.

Asked for by robot_models' `can_bus` contract (Pendulum Milestone 1): the mjbots fdcanusb becomes a part read through the
like_keras component interface like every other part, so its read and settings must be robot_msgs messages (a plain
dataclass has no wire layout, and like_keras' DataRecorder skips it).
"""

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs.control import CAN_BUS_STATES, CanBusSettings, CanBusStatus, Can, Usb
from robot_msgs.std import Header

ADAPTER = Usb(0x0483, 0x5740, serial="272813EF", port_path="7-1")


def test_bus_states_are_iso_11898s_four_fault_confinement_states() -> None:
    assert CAN_BUS_STATES == ("active", "warning", "passive", "bus_off")


def test_a_status_carries_state_counts_error_counters_bitrates_and_the_adapter() -> None:
    status = CanBusStatus(state="warning", tx_frame_count=120, rx_frame_count=118, tx_error_count=96, rx_error_count=0,
                          nominal_bitrate=1e6, data_bitrate=5e6, adapter=ADAPTER, header=Header(12.5, "fdcanusb"))
    assert status.state == "warning" and status.adapter == ADAPTER
    assert (status.tx_frame_count, status.rx_frame_count, status.tx_error_count, status.rx_error_count) == (120, 118, 96, 0)
    assert (status.nominal_bitrate, status.data_bitrate) == (1e6, 5e6)
    assert from_dict(to_dict(status)) == status


def test_a_status_defaults_to_an_active_bus_with_everything_unreported() -> None:
    status = CanBusStatus()
    assert status.state == "active"
    assert status.tx_frame_count is None and status.tx_error_count is None and status.nominal_bitrate is None
    assert status.adapter is None


def test_any_device_address_names_the_adapter() -> None:
    status = CanBusStatus(adapter=Can("pi3hat:1"))
    assert from_dict(to_dict(status)).adapter == Can("pi3hat:1")
    with pytest.raises(TypeError, match="DeviceAddress"):
        CanBusStatus(adapter="usb:0483:5740")


@pytest.mark.parametrize("state", ["error_passive", "ACTIVE", "", "off"])
def test_an_unknown_bus_state_is_refused(state: str) -> None:
    with pytest.raises(ValueError, match="active"):
        CanBusStatus(state=state)


@pytest.mark.parametrize("name", ["tx_frame_count", "rx_frame_count", "tx_error_count", "rx_error_count"])
def test_counts_are_non_negative_ints(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        CanBusStatus(**{name: -1})
    with pytest.raises(TypeError, match=name):
        CanBusStatus(**{name: 1.5})
    with pytest.raises(TypeError, match=name):
        CanBusStatus(**{name: True})


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_bitrates_are_finite_and_positive(value: float) -> None:
    with pytest.raises(ValueError, match="nominal_bitrate"):
        CanBusStatus(nominal_bitrate=value)
    with pytest.raises(ValueError, match="data_bitrate"):
        CanBusSettings(data_bitrate=value)


def test_settings_are_bitrates_fd_and_termination_none_unsupported() -> None:
    settings = CanBusSettings(nominal_bitrate=1_000_000, data_bitrate=5_000_000, fd=True, termination=False)
    assert settings.nominal_bitrate == 1e6 and isinstance(settings.nominal_bitrate, float)
    assert settings.fd is True and settings.termination is False
    assert from_dict(to_dict(settings)) == settings
    blank = CanBusSettings()
    assert (blank.nominal_bitrate, blank.data_bitrate, blank.fd, blank.termination) == (None, None, None, None)


def test_switches_are_bools() -> None:
    with pytest.raises(TypeError, match="fd"):
        CanBusSettings(fd=1)
    with pytest.raises(TypeError, match="termination"):
        CanBusSettings(termination="on")
    with pytest.raises(TypeError, match="nominal_bitrate"):
        CanBusSettings(nominal_bitrate=True)
