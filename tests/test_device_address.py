"""DeviceAddress: which physical device a driver claims, over any transport (USB, Ethernet, CAN, serial tty).

Zach, 2026-12-10: a driver's `matches` must not be USB-only - "also support ethernet, etc different types".
"""

import dataclasses

import pytest

from robot_msgs import from_dict, to_dict
from robot_msgs.control import (
    DEVICE_ADDRESS_TYPES,
    Block,
    Can,
    Cpu,
    DeviceAddress,
    Ethernet,
    Host,
    Hwmon,
    Memory,
    NetworkInterface,
    Pci,
    Serial,
    Usb,
    address_key,
    matches,
    parse_address_key,
)

# Keys as RobotDx (/home/bam/io-diagnostics) writes them today: io_diagnostics/tree.py usb_hardware_id and
# io_diagnostics/recovery/device.py's can:<adapter serial>/<node>.
ROUND_TRIPS = [
    (Usb(0x3564, 0xFEF4, port_path="1-2"), "usb:3564:fef4@1-2"),
    (Usb(0x0483, 0x5740, serial="272813EF"), "usb:0483:5740:272813EF"),
    (Usb(0x8086, 0x0B5B, serial="218622274411", port_path="1-7.2"), "usb:8086:0b5b:218622274411@1-7.2"),
    (Usb(0x8086, 0x0B07), "usb:8086:0b07"),
    # product_id None = any product of the vendor; spelled as RobotDx's recovery profiles spell it (usb:3564:*)
    (Usb(0x38E5), "usb:38e5:*"),
    (Usb(0x38E5, serial="218622274411"), "usb:38e5:*:218622274411"),
    (Usb(0x38E5, port_path="1-7.2"), "usb:38e5:*@1-7.2"),
    (Ethernet(host="192.168.1.67", port=47911), "eth:192.168.1.67:47911"),
    (Ethernet(host="192.168.1.67"), "eth:192.168.1.67"),
    (Ethernet(host="fe80::1", port=50051), "eth:[fe80::1]:50051"),
    (Ethernet(mdns="d555-1234.local"), "eth:#d555-1234.local"),
    (Ethernet(port=5000, mdns="d555-1234.local"), "eth::5000#d555-1234.local"),
    (Ethernet(host="10.0.0.5", port=5000, mdns="d555-1234.local"), "eth:10.0.0.5:5000#d555-1234.local"),
    (Ethernet(), "eth:"),
    (Can("272813EF", 11), "can:272813EF/11"),
    (Can("pi3hat:1", 3), "can:pi3hat:1/3"),
    (Can("272813EF"), "can:272813EF"),
    (Serial("/dev/serial/by-id/usb-mjbots_fdcanusb_272813EF-if00"), "tty:/dev/serial/by-id/usb-mjbots_fdcanusb_272813EF-if00"),
    # 0.30: a computer and its own parts (Zach, 2026-12-10: "the computer is a part just like any of the other parts")
    (Host("bam-gpu"), "host:bam-gpu"),
    (Pci("0000:01:00.0"), "pci:0000:01:00.0"),
    (Pci(), "pci:"),
    (Block("nvme0n1"), "block:nvme0n1"),
    (Block(), "block:"),
    (NetworkInterface("enp5s0"), "net:enp5s0"),
    (NetworkInterface(), "net:"),
    (Hwmon("it8689", "fan2"), "hwmon:it8689/fan2"),
    (Hwmon("it8689"), "hwmon:it8689"),
    (Cpu(0), "cpu:0"),
    (Cpu(), "cpu:"),
    (Memory(0), "memory:0"),
    (Memory(), "memory:"),
]


@pytest.mark.parametrize(("address", "key"), ROUND_TRIPS, ids=[key for _, key in ROUND_TRIPS])
def test_key_round_trips_for_every_transport(address, key):
    assert address_key(address) == key
    assert parse_address_key(key) == address
    assert address_key(parse_address_key(key)) == key


def test_every_transport_is_a_device_address_and_covered():
    covered = {type(address) for address, _ in ROUND_TRIPS}
    assert covered == set(DEVICE_ADDRESS_TYPES) == {Usb, Ethernet, Can, Serial, Host, Pci, Block, NetworkInterface, Hwmon, Cpu, Memory}
    for address, _ in ROUND_TRIPS:
        assert isinstance(address, DeviceAddress)


def test_construction_keeps_the_fields():
    usb = Usb(0x3564, 0xFEF4, serial="ABC", port_path="1-2")
    assert (usb.vendor_id, usb.product_id, usb.serial, usb.port_path) == (0x3564, 0xFEF4, "ABC", "1-2")
    eth = Ethernet(host="192.168.1.67", port=47911)
    assert (eth.host, eth.port, eth.mdns) == ("192.168.1.67", 47911, None)
    assert (Can("272813EF", 11).bus, Can("272813EF", 11).node_id) == ("272813EF", 11)
    assert Serial("/dev/ttyACM0").path == "/dev/ttyACM0"


@pytest.mark.parametrize("address", [address for address, _ in ROUND_TRIPS], ids=lambda a: type(a).__name__)
def test_addresses_are_frozen_hashable_values(address):
    field = dataclasses.fields(address)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(address, field, None)
    assert hash(address) == hash(parse_address_key(address_key(address)))
    assert from_dict(to_dict(address)) == address


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: Usb(-1, 0x1), ValueError),
        (lambda: Usb(0x10000, 0x1), ValueError),
        (lambda: Usb(True, 0x1), TypeError),
        (lambda: Usb("3564", 0x1), TypeError),
        (lambda: Usb(0x1, 0x1, serial=""), ValueError),
        (lambda: Usb(0x1, 0x1, serial="a@b"), ValueError),
        (lambda: Usb(0x1, 0x1, port_path="1:2"), ValueError),
        (lambda: Usb(0x1, "*"), TypeError),
        (lambda: Usb(0x1, -1), ValueError),
        (lambda: Ethernet(port=0), ValueError),
        (lambda: Ethernet(port=70000), ValueError),
        (lambda: Ethernet(host=""), ValueError),
        (lambda: Ethernet(host="a#b"), ValueError),
        (lambda: Can("", 1), ValueError),
        (lambda: Can("a/b", 1), ValueError),
        (lambda: Can("bus", -1), ValueError),
        (lambda: Can("bus", True), TypeError),
        (lambda: Serial(""), ValueError),
        (lambda: Host(""), ValueError),
        (lambda: Host("bam gpu"), ValueError),
        (lambda: Pci("00000000:01:00.0"), ValueError),  # NVML's 8-hex domain: a driver shortens it first
        (lambda: Pci("0000:0A:00.0"), ValueError),  # sysfs writes hex in lower case
        (lambda: Pci("01:00.0"), ValueError),
        (lambda: Pci(1), TypeError),
        (lambda: Block("nvme0n1/p1"), ValueError),
        (lambda: NetworkInterface(""), ValueError),
        (lambda: Hwmon("", "fan1"), ValueError),
        (lambda: Hwmon("it8689", "a/b"), ValueError),
        (lambda: Cpu(-1), ValueError),
        (lambda: Cpu(True), TypeError),
        (lambda: Memory(-1), ValueError),
    ],
)
def test_bad_fields_are_refused(build, error):
    with pytest.raises(error):
        build()


@pytest.mark.parametrize("key", ["", "usb:", "usb:3564", "usb:zzzz:0001", "usb:*:0001", "usb:*", "usb:3564:**", "usb:3564:", "i2c:1-0050", "pci:0000:0d:00", "cpu:x", "memory:-1", "host:", "hwmon:/fan2", "can:/3", "can:bus/x", "tty:", "eth:host:port", "eth:[fe80::1"])
def test_bad_keys_are_refused(key):
    with pytest.raises(ValueError):
        parse_address_key(key)


def test_hex_ids_parse_in_either_case_and_render_lowercase():
    assert parse_address_key("usb:8086:0B5B@1-7") == Usb(0x8086, 0x0B5B, port_path="1-7")
    assert address_key(parse_address_key("usb:8086:0B5B@1-7")) == "usb:8086:0b5b@1-7"


# ── matches: None in the pattern is a wildcard ───────────────────────────────


def test_usb_pattern_without_serial_or_port_matches_any_such_device():
    obsbot = Usb(0x3564, 0xFEF4)
    assert matches(obsbot, Usb(0x3564, 0xFEF4, serial="X1", port_path="1-2"))
    assert matches(obsbot, Usb(0x3564, 0xFEF4))
    assert not matches(obsbot, Usb(0x3564, 0xFEF5, port_path="1-2"))
    assert not matches(obsbot, Usb(0x8086, 0xFEF4))


def test_usb_pattern_with_a_serial_claims_only_that_unit():
    one = Usb(0x0483, 0x5740, serial="272813EF")
    assert matches(one, Usb(0x0483, 0x5740, serial="272813EF", port_path="7-1"))
    assert not matches(one, Usb(0x0483, 0x5740, serial="9E2C8D01", port_path="7-1"))
    assert not matches(one, Usb(0x0483, 0x5740, port_path="7-1"))  # the found device must show the serial


def test_ethernet_wildcards():
    assert matches(Ethernet(), Ethernet(host="10.0.0.5", port=5000))
    assert matches(Ethernet(mdns="d555-1234.local"), Ethernet(host="10.0.0.5", port=5000, mdns="d555-1234.local"))
    assert matches(Ethernet(host="10.0.0.5"), Ethernet(host="10.0.0.5", port=5000))
    assert not matches(Ethernet(host="10.0.0.5", port=5001), Ethernet(host="10.0.0.5", port=5000))


def test_can_pattern_without_a_node_claims_every_node_on_the_bus():
    assert matches(Can("272813EF"), Can("272813EF", 11))
    assert matches(Can("272813EF", 11), Can("272813EF", 11))
    assert not matches(Can("272813EF", 11), Can("272813EF", 12))
    assert not matches(Can("272813EF"), Can("9E2C8D01", 11))


def test_serial_matches_its_path_only():
    assert matches(Serial("/dev/ttyACM0"), Serial("/dev/ttyACM0"))
    assert not matches(Serial("/dev/ttyACM0"), Serial("/dev/ttyACM1"))


def test_a_pattern_never_matches_another_transport():
    assert not matches(Ethernet(), Usb(0x3564, 0xFEF4))
    assert not matches(Can("272813EF"), Serial("/dev/ttyACM0"))


def test_matches_refuses_non_addresses():
    with pytest.raises(TypeError):
        matches("usb:3564:fef4", Usb(0x3564, 0xFEF4))
    with pytest.raises(TypeError):
        address_key("usb:3564:fef4")


def test_usb_pattern_without_a_product_id_claims_every_product_of_the_vendor():
    # The RealSense driver claims any Intel RealSense product (vendor 0x38E5), not one pid.
    any_realsense = Usb(0x38E5)
    assert any_realsense.product_id is None
    assert matches(any_realsense, Usb(0x38E5, 0x0B5B, serial="218622274411", port_path="1-7.2"))
    assert matches(any_realsense, Usb(0x38E5, 0x0B07))
    assert matches(any_realsense, Usb(0x38E5))
    assert not matches(any_realsense, Usb(0x8086, 0x0B5B))
    # a found device with no product id matches only a wildcard pattern
    assert not matches(Usb(0x38E5, 0x0B5B), Usb(0x38E5))


def test_wildcard_product_id_survives_the_wire():
    assert from_dict(to_dict(Usb(0x38E5))) == Usb(0x38E5)
    assert parse_address_key("usb:38E5:*") == Usb(0x38E5)


# ── 0.30: a computer and its own parts ───────────────────────────────────────


def test_a_computers_parts_match_by_kind_and_wildcard():
    # the computer driver claims every part of every kind on its machine; a pattern with None is any of that kind
    assert matches(Pci(), Pci("0000:01:00.0")) and not matches(Pci("0000:02:00.0"), Pci("0000:01:00.0"))
    assert matches(Hwmon("it8689"), Hwmon("it8689", "fan2")) and not matches(Hwmon("nct6798"), Hwmon("it8689", "fan2"))
    assert matches(Block(), Block("nvme0n1")) and matches(NetworkInterface(), NetworkInterface("enp5s0"))
    assert matches(Cpu(), Cpu(0)) and matches(Memory(), Memory(0)) and not matches(Cpu(1), Cpu(0))
    assert matches(Host("bam-gpu"), Host("bam-gpu")) and not matches(Host("bam-gpu"), Host("arm-minipc"))
    # a Host is not an Ethernet device, and a GPU's Pci is not its NVML index
    assert not matches(Ethernet(host="bam-gpu"), Host("bam-gpu")) and not matches(Pci(), Block("nvme0n1"))
