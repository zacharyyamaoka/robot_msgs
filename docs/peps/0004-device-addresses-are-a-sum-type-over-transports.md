---
type: decision
id: "0004"
title: "Device addresses are a sum type over transports, not USB ids"
package: robot_msgs
status: accepted
date: 2026-12-10
decided_by: Zach
supersedes:
superseded_by:
related: ["[[0003-hardware-component-contract-v1]]"]
tags: [decision]
---

# 0004 · Device addresses are a sum type over transports, not USB ids

## Context
Three standalone device-driver packages are about to be written (`/home/bam/driver_moteus`, `/home/bam/driver_obsbot`,
`/home/bam/driver_realsense`). Each declares `matches`: which physical devices it claims. The first sketch keyed that on
USB vendor/product ids. Zach, 2026-12-10, on the driver design: *"also support ethernet, etc different types"*. A
RealSense D555 is reached over PoE (IP / mDNS), a moteus board is a node behind an fdcanusb or a pi3hat, a bare UART is a
tty path; none of those is a USB id. Since every package depends on robot_msgs and shared types live only here, the
address type had to land in robot_msgs first and alone (a contract barrier for the three driver lanes).

## Options
- **USB ids only** (`vendor_id`, `product_id`, optional serial). Lost: Zach ruled it out; an Ethernet camera or a CAN
  node has none, so each driver would invent its own side channel.
- **One open string key** (`"usb:3564:fef4@1-2"`, `"can:272813EF/11"`), drivers parse it. Lost: every consumer
  re-parses and re-validates, and wildcard matching becomes string globbing with no field meaning.
- **A sum type of frozen dataclasses, one per transport, plus a key string** (chosen). Typed fields for code, a stable
  string for files, logs and RobotDx.

## Decision
`robot_msgs.control.device_address` (exported from `robot_msgs.control`): `Usb(vendor_id, product_id, serial=None,
port_path=None)`, `Ethernet(host=None, port=None, mdns=None)`, `Can(bus, node_id=None)`, `Serial(path)`, each a frozen
`Msg`; `DeviceAddress = Usb | Ethernet | Can | Serial`; pure functions `address_key`, `parse_address_key` (exact
round-trip) and `matches(pattern, found)` where a `None` field in the pattern is a wildcard and a different transport
never matches.

Keys follow RobotDx (`/home/bam/io-diagnostics`) exactly where it already has a form: `usb:<vid>:<pid>:<serial>`
/ `usb:<vid>:<pid>@<port>` (`io_diagnostics/tree.py` `usb_hardware_id`) and `can:<adapter serial>/<node>`
(`io_diagnostics/recovery/device.py`). New forms: `eth:[<host>][:<port>][#<mdns>]` (IPv6 bracketed) and `tty:<path>`.
WHY `tty:` and not `serial:`: RobotDx already uses `serial:<USB serial number>` for adapters, so a `serial:<path>` key
would be ambiguous with it. WHY `Can.node_id` may be None: a moteus driver claims every node on its adapter.

## Consequences
- Drivers declare `matches = (Usb(0x3564, 0xFEF4),)` or `(Ethernet(mdns=...),)` or `(Can("272813EF"),)` and test a scan
  result with one function; a new transport is one more dataclass in the union, additive (minor bump).
- `Usb.serial` may not contain `@`, `Usb.port_path` no `:` or `@`, `Can.bus` no `/`, `Ethernet` fields no `#`: those
  characters separate key fields. Real USB serials, sysfs paths and fdcanusb serials never contain them.
- Catalogued (`tests/catalog.py`), so the contract / storage / like_keras-wire suites cover all four; no ROS mapping
  (`tests/test_ros.py` UNMAPPED). Tests: `tests/test_device_address.py`. Released in robot_msgs 0.28.0.

## Amendment 0.30 (2026-12-10): a computer and its own parts

Zach, 2026-12-10: *"the computer driver should basically just work like any of the other drivers. the computer is a part
just like any of the other parts. and really the computer also has its sub parts, RAM, GPU, etc each of these are actually
their own Part."* A driver's `discover()` returns one address per part it answers for, so the computer driver
(`/home/bam/driver_computer`) returns the computer and one address per processor, memory pool, GPU, fan, drive and network
interface, as `driver_moteus` returns an adapter and its bus. Before this the computer was spelled `Ethernet(host=...)`,
which says "a device reached over IP", not "this machine", and its parts had no address at all.

Additive (minor bump to 0.30.0), seven more members of the union, each named the way the operating system names the thing:

| type | key | the part |
|---|---|---|
| `Host(name)` | `host:bam-gpu` | a computer by its host name (RobotDx's Computer row) |
| `Pci(slot=None)` | `pci:0000:01:00.0` | a PCI Express device by its sysfs slot (a GPU; NVML's 8-hex domain is shortened by the driver) |
| `Block(name=None)` | `block:nvme0n1` | a whole drive by its kernel block device name |
| `NetworkInterface(name=None)` | `net:enp5s0` | a network interface by its kernel name |
| `Hwmon(chip, channel=None)` | `hwmon:it8689/fan2` | a hardware-monitor channel (a fan header) |
| `Cpu(package=None)` | `cpu:0` | a processor by its physical package id |
| `Memory(node=None)` | `memory:0` | a pool of RAM by its NUMA node (a desktop: node 0, all of it) |

- **Addresses, not wiring.** These say *which* part; *what is plugged into what* (a GPU in a PCIe slot of the computer) is
  RobotDx's connection tree, discovered, never encoded here.
- **Machine-local, as USB port paths are.** None carries the host name: a driver's addresses are the ones on its own
  machine; `Host` names the machine.
- **One test entry changed**: `pci:0000:0d:00.0` was in the bad-key list as an unknown transport; it is a valid key now and
  `i2c:1-0050` stands in for "unknown transport".
- **Rejected:** one generic `Internal(kind, name)` member (the open string key this PEP already lost on: every consumer would
  parse `kind`), and `Ethernet(host=...)` for the computer (wrong transport).
