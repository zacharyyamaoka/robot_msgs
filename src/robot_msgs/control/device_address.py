"""DeviceAddress — which physical device a driver claims, over any transport: ``Usb`` | ``Ethernet`` | ``Can`` | ``Serial``.

A device driver declares the devices it claims as a pattern (``Usb(0x3564, 0xFEF4)``: any OBSBOT) and checks what a scan
found against it with `matches` (``None`` in the pattern is a wildcard). `address_key` renders one address as the string
RobotDx (/home/bam/io-diagnostics) already keys devices by, and `parse_address_key` reads it back:

- ``usb:<vid>:<pid>[:<serial>][@<port path>]`` — vid/pid as 4 lowercase hex digits; RobotDx's ``usb:3564:fef4@1-2`` (no
  serial: the sysfs port path) and ``usb:0483:5740:272813EF`` (with one). An address with both carries both. A pattern
  with no product id (any product of the vendor) writes ``*`` for it: ``usb:38e5:*``, as RobotDx's recovery profiles
  spell their claims (``usb:3564:*``).
- ``eth:[<host>][:<port>][#<mdns name>]`` — an IPv6 host in brackets (``eth:[fe80::1]:50051``).
- ``can:<bus>[/<node id>]`` — RobotDx's recovery key ``can:<adapter serial>/<node>``; the bus is the fdcanusb serial or
  a pi3hat bus (``pi3hat:1``). No node id = every node on that bus.
- ``tty:<path>`` — a serial port by its path (``/dev/serial/by-id/...``).

WHY a sum type over transports, not USB ids (Zach, 2026-12-10: "also support ethernet, etc different types"): a RealSense
D555 over PoE, a moteus board behind an fdcanusb or a pi3hat and an OBSBOT on USB are all devices a driver claims; one
USB-only `matches` could name only the last. See docs/peps/0004-device-addresses-are-a-sum-type-over-transports.md.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from robot_msgs._core import Msg, set_field

_USB_ID_MAX = 0xFFFF
_PORT_MAX = 65535
# WHY 29 bits: the CAN extended-frame id space; moteus uses 1..127, other buses (Damiao, RobStride) can go wider.
_CAN_ID_LIMIT = 1 << 29
_HEX = frozenset("0123456789abcdefABCDEF")
_USB_ANY = "*"  # the key's product id for a vendor-wide pattern (RobotDx: ``usb:3564:*``)


def _int_in(owner: str, name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner}.{name} is an int, got {type(value).__name__} {value!r}")
    if not low <= value <= high:
        raise ValueError(f"{owner}.{name} must be in [{low}, {high}], got {value}")
    return value


def _text(owner: str, name: str, value: object, forbidden: str = "") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{owner}.{name} is a str, got {type(value).__name__} {value!r}")
    if not value or value != value.strip() or any(ch.isspace() for ch in value):
        raise ValueError(f"{owner}.{name} is non-empty with no whitespace, got {value!r}")
    bad = sorted({ch for ch in value if ch in forbidden})
    if bad:
        # WHY: these characters separate the fields of the key, so a value holding one would not read back.
        raise ValueError(f"{owner}.{name} may not contain {''.join(bad)!r} (a key separator), got {value!r}")
    return value


@dataclass(frozen=True, eq=False, repr=False)
class Usb(Msg):
    """A USB device: `vendor_id` / `product_id` (ints, 0..0xFFFF), the iSerial descriptor `serial` and the sysfs port
    path `port_path` (``"1-2"``, ``"7-1.3"``; changes with the socket). Patterns leave `serial` / `port_path` None, and
    may leave `product_id` None too: ``Usb(0x38E5)`` is any product of that vendor (key ``usb:38e5:*``).

    WHY product_id may be None (0.29): a driver for a family (the RealSense driver: every product of vendor 0x38E5)
    claims a vendor, not one pid; a pid list would go stale with each new model.
    """

    vendor_id: int
    product_id: int | None = None
    serial: str | None = None
    port_path: str | None = None

    def __post_init__(self) -> None:
        set_field(self, "vendor_id", _int_in("Usb", "vendor_id", self.vendor_id, 0, _USB_ID_MAX))
        if self.product_id is not None:
            set_field(self, "product_id", _int_in("Usb", "product_id", self.product_id, 0, _USB_ID_MAX))
        if self.serial is not None:
            _text("Usb", "serial", self.serial, "@")
        if self.port_path is not None:
            _text("Usb", "port_path", self.port_path, ":@")


@dataclass(frozen=True, eq=False, repr=False)
class Ethernet(Msg):
    """A device on IP: `host` (an IPv4/IPv6 address or a DNS name), `port` (1..65535) and/or its mDNS name `mdns`
    (``"d555-1234.local"``). Every field may be None; ``Ethernet()`` as a pattern is any IP device."""

    host: str | None = None
    port: int | None = None
    mdns: str | None = None

    def __post_init__(self) -> None:
        if self.host is not None:
            _text("Ethernet", "host", self.host, "#/[]")
        if self.port is not None:
            set_field(self, "port", _int_in("Ethernet", "port", self.port, 1, _PORT_MAX))
        if self.mdns is not None:
            _text("Ethernet", "mdns", self.mdns, "#/:[]")


@dataclass(frozen=True, eq=False, repr=False)
class Can(Msg):
    """A node on a CAN bus: `bus` names the adapter (an fdcanusb's serial ``"272813EF"``, a pi3hat bus ``"pi3hat:1"``),
    `node_id` the node's id (moteus: its CAN id). ``node_id=None`` = every node on that bus (a pattern)."""

    bus: str
    node_id: int | None = None

    def __post_init__(self) -> None:
        _text("Can", "bus", self.bus, "/")
        if self.node_id is not None:
            set_field(self, "node_id", _int_in("Can", "node_id", self.node_id, 0, _CAN_ID_LIMIT - 1))


@dataclass(frozen=True, eq=False, repr=False)
class Serial(Msg):
    """A serial port by `path` (``"/dev/serial/by-id/usb-mjbots_fdcanusb_272813EF-if00"``, ``"/dev/ttyACM0"``)."""

    path: str

    def __post_init__(self) -> None:
        _text("Serial", "path", self.path)


DeviceAddress = Usb | Ethernet | Can | Serial
"""Which physical device: one transport's address. ``isinstance(x, DeviceAddress)`` works."""

DEVICE_ADDRESS_TYPES: tuple[type[Msg], ...] = (Usb, Ethernet, Can, Serial)


def _check(address: object, role: str = "address") -> None:
    if not isinstance(address, DEVICE_ADDRESS_TYPES):
        raise TypeError(f"{role} must be a DeviceAddress (Usb | Ethernet | Can | Serial), got {type(address).__name__}")


def address_key(address: DeviceAddress) -> str:
    """The stable string for `address`, in RobotDx's key style; `parse_address_key` reads it back exactly."""

    _check(address)
    if isinstance(address, Usb):
        product = _USB_ANY if address.product_id is None else f"{address.product_id:04x}"
        key = f"usb:{address.vendor_id:04x}:{product}"
        if address.serial is not None:
            key += f":{address.serial}"
        if address.port_path is not None:
            key += f"@{address.port_path}"
        return key
    if isinstance(address, Ethernet):
        host = address.host or ""
        if ":" in host:
            host = f"[{host}]"
        key = f"eth:{host}"
        if address.port is not None:
            key += f":{address.port}"
        if address.mdns is not None:
            key += f"#{address.mdns}"
        return key
    if isinstance(address, Can):
        return f"can:{address.bus}" + (f"/{address.node_id}" if address.node_id is not None else "")
    return f"tty:{address.path}"


def _hex_id(key: str, text: str) -> int:
    if not 1 <= len(text) <= 4 or not set(text) <= _HEX:
        raise ValueError(f"device key {key!r}: USB ids are 1-4 hex digits, got {text!r}")
    return int(text, 16)


def _number(key: str, text: str) -> int:
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"device key {key!r}: expected a decimal number, got {text!r}")
    return int(text)


def parse_address_key(key: str) -> DeviceAddress:
    """Read `address_key`'s string back into its address. Raises ValueError on an unknown transport or a malformed key."""

    if not isinstance(key, str):
        raise TypeError(f"a device key is a str, got {type(key).__name__}")
    transport, colon, body = key.partition(":")
    if not colon:
        raise ValueError(f"device key {key!r}: expected '<transport>:...' (usb, eth, can, tty)")
    if transport == "usb":
        ids, at, port_path = body.rpartition("@") if "@" in body else (body, "", None)
        parts = ids.split(":", 2)
        if len(parts) < 2:
            raise ValueError(f"device key {key!r}: expected usb:<vid>:<pid|*>[:<serial>][@<port path>]")
        serial = parts[2] if len(parts) == 3 else None
        product_id = None if parts[1] == _USB_ANY else _hex_id(key, parts[1])
        return Usb(_hex_id(key, parts[0]), product_id, serial=serial, port_path=port_path)
    if transport == "eth":
        where, hash_, mdns = body.partition("#")
        if where.startswith("["):
            close = where.find("]")
            if close < 0:
                raise ValueError(f"device key {key!r}: an IPv6 host needs its closing ']'")
            host, rest = where[1:close], where[close + 1 :]
            if rest and not rest.startswith(":"):
                raise ValueError(f"device key {key!r}: expected ':<port>' after the IPv6 host")
            port = rest[1:] if rest else None
        else:
            host, colon, port = where.partition(":")
            port = port if colon else None
        return Ethernet(
            host=host or None,
            port=_number(key, port) if port is not None else None,
            mdns=mdns if hash_ else None,
        )
    if transport == "can":
        bus, slash, node = body.rpartition("/") if "/" in body else (body, "", "")
        return Can(bus, _number(key, node) if slash else None)
    if transport == "tty":
        return Serial(body)
    raise ValueError(f"device key {key!r}: unknown transport {transport!r} (usb, eth, can, tty)")


def matches(pattern: DeviceAddress, found: DeviceAddress) -> bool:
    """True when `found` is a device `pattern` claims: the same transport, and every field the pattern sets equal to
    `found`'s (``None`` in the pattern is a wildcard; ``None`` in `found` matches only a wildcard)."""

    _check(pattern, "pattern")
    _check(found, "found")
    if type(pattern) is not type(found):
        return False
    for field in fields(pattern):
        wanted = getattr(pattern, field.name)
        if wanted is not None and wanted != getattr(found, field.name):
            return False
    return True


__all__ = [
    "DEVICE_ADDRESS_TYPES",
    "Can",
    "DeviceAddress",
    "Ethernet",
    "Serial",
    "Usb",
    "address_key",
    "matches",
    "parse_address_key",
]
