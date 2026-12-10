---
type: decision
id: "0003"
title: "Hardware component contract v1 (hwc/1)"
package: robot_msgs
status: accepted
date: 2026-12-09
tags: [decision]
---

# PEP 0003 — Hardware component contract v1 (hwc/1)

- **Status:** Frozen, `hwc/1`, 2026-12-09 (robot_msgs 0.26.0). A contract barrier: it landed alone, before any hardware
  folder, CLI or backend uses it.
- **Adds to `robot_msgs.control`:** `PartUse`, `ComponentSpec`, `HardwareDescription`, `HardwareFolder`, `LockMismatch`,
  `folder_hash`, `write_lock`, `load_hardware_folder`, `Sample`, `CONTRACT_VERSION`, `STATE_UNITS`, `components`, `samples`,
  the `verbs` module, and on `HardwareInterface`: `from_hardware_folder`, `identity()`, `rezero()`, `last_read_wall_s`,
  `hardware`.
- **Additive only.** No existing name, signature or behaviour changes. `ServoState` and `Header` are untouched, so every
  recorded golden (sim2real `test_hardware_interface_golden.py`) stays bit-identical.
- **Goal:** Zach, Daily Note 2026-12-09, *Goal: Finish Hardware Interface*: *"Any robot, I can describe it in CAD, and then
  with 1 click you get a hardware interface, that allows you to control in multiple backends, real, sim, etc."*
- **Extends:** like_keras `docs/CONTRACT.md` §8 (standard facilities: log, metrics, health, params, lifecycle) to a
  robot's hardware.

## 1. What a component is

A **component** is one addressable device: in v1, **one joint's servo** (a moteus board and the motor, gearbox and
encoder it drives). It is named by its joint name, the same name a `HardwareInterface`, a `ServoCommand` and a `ServoState`
use. Its record is a `ComponentSpec`:

| Field | Type, default | Meaning |
|---|---|---|
| `name` | `str` | the joint name |
| `can_id` | `int` | the board's id on the description's bus |
| `sign`, `offset_rad` | `int = 1`, `float = 0.0` | ``joint = sign * servo + offset_rad``, exactly `Servo` |
| `kind` | `str = "revolute"` | `revolute` (rad, rad/s, N·m) or `prismatic` (m, m/s, N) |
| `frame` | `str = ""` | the joint frame in the robot description; `""` means `name` |
| `parts` | `tuple[PartUse, ...] = ()` | robotparts ids with a role: driver, motor, gearbox, encoder, sensor |
| `gear_ratio` | `float = 1.0` | a design reduction that is not a gearbox part (a cable drive); `sources` says which |
| `position_range` | `tuple[float, float] \| None` | from the description or the hard stops |
| `home` | `float = 0.0` | the home position |
| `identity` | `Mapping[str, str]` | the board identity expected (`uuid_prefix`, `firmware`) |
| `sources` | `Mapping[str, str]` | field -> where its value came from |

`PartUse(part_id, role, note="")` holds **no datasheet numbers**. A torque limit or winding temperature is looked up in
robotparts by id, never retyped (a retyped number drifts from its datasheet).

A `HardwareDescription(name, version, bus, components, transports, settings, backends, children, frame, sources)` is what
exists and how to talk to it: one bus (v1), its components (unique names), bus -> device transports, the interface
settings of record (keyed exactly as `HardwareInterface.settings()`), backend name -> a key its owner understands (opaque to
robot_msgs; sim2real reads it) and its sub-assembly folder names. `robot_config()` is
``RobotConfig.for_hardware(name, JointTable(bus, {c.name: Servo(c.can_id, sign=c.sign, offset_rad=c.offset_rad)}), transports)``,
so the folder is the one place a CAN id lives.

## 2. The channels

Every component answers six channels. They map onto the existing `HardwareInterface`: nothing is renamed, and the new
pieces are additive.

| Channel | HardwareInterface | `samples(hw)` rows |
|---|---|---|
| **State** | `read()` -> `ServoState` | one per joint per measured field (position, velocity, effort, temperature, voltage, fault), unit from `STATE_UNITS[kind]` |
| **Config** | `settings()` (a dataclass_values `Value` carries unit / low / high) + `configure(**values)` (validate -> set -> read back; RuntimeError on mismatch) | one per setting |
| **Status** | `status()` ∈ initialization / operational / maintenance / offline | `mode` |
| **Dx** | `diagnostics()` -> `DiagnosticRecord` | `level`, `message` |
| **Logs** | `logs()` -> the newest 1000 `LogRecord`s | `count`, `last` |
| **Identity** (new) | `identity()` | contract, robot, bus, description_hash; can_id / sign / offset_rad per joint; a board's fields when the backend reports them |

`metrics()` stays beside the six, outside the contract.

`identity()` returns ``{"contract": "hwc/1", "robot", "bus", "joints": {name: {"can_id", "sign", "offset_rad"}},
"description_hash"}`` from the table and the hardware folder (`""` without one). A backend's own `identity()` is merged
over it and wins: a real board reports `boards: {name: {uuid_prefix, firmware, ...}}`, and a check compares that with
`ComponentSpec.identity`.

### Per-sample rules

A `Sample(component, channel, field, value, unit, frame, stamp, wall_s, low=None, high=None)` is one row:

- `stamp` is the **source clock**: sim time on a simulated backend, the backend's time on real (`ServoState.header.stamp`).
- `wall_s` is the **host wall clock** when the interface received it (`hw.last_read_wall_s`, set by every successful
  `read()`; interface-level rows use the snapshot's `now`).
- `age_s(now) = now - wall_s`.
- `unit` is SI (`STATE_UNITS` by `ComponentSpec.kind`, a setting's `Value` unit); a display may convert (degrees), the row
  never does.
- `frame` is `ComponentSpec.frame or name` for state rows, `""` for interface-level rows.
- `low` / `high` are the declared range when there is one (a position's `position_range`, a setting's Value range).

## 3. The hardware folder

```
<folder>/hardware.py          HARDWARE: HardwareDescription; optional robot_description() -> the nominal description
<folder>/calibration/         the calibrated-values slot: README.md only in v1, never read, never hashed
<folder>/<child>/             one hardware folder per name in HARDWARE.children
<folder>/hardware.lock.json   generated, never hand-edited
```

- **Hash.** `folder_hash(path)` = `"sha256:" + hex` of: the folder's own files sorted by posix relpath, each fed as
  ``relpath \0 bytes \0``, excluding `hardware.lock.json`, `calibration/**`, `__pycache__/**`, `*.pyc`, dotfiles and child
  subtrees; then for each child in declared order ``child:<name> \0 <child hash> \0``. A parent pins its children
  transitively. Only relative paths and bytes go in, so the hash is the same from any cwd and after a move.
- **Lock.** `write_lock(path)` locks children first, recursively, and writes (JSON, indent 2, sorted keys)
  `{"format": "hwc-lock/1", "name", "version", "content_hash", "children": [{"name", "path", "version", "content_hash"}]}`.
- **Load.** `load_hardware_folder(path, *, verify=True)` -> `HardwareFolder(path, hardware, content_hash, children)`. It
  raises `LockMismatch(ValueError)` on a missing lock, a stale own hash or a child whose hash is not the one pinned, naming
  the folder and both hashes. `flat()` is the description with every child's components (all buses must agree);
  `robot_config()` is `flat().robot_config()`; `description()` calls the folder's `robot_description()` (None when it has
  none; imported lazily so hashing never builds a description); `calibration_dir` is the slot.
- **CLI.** `python -m robot_msgs.control.hardware_folder {show,lock,verify} <dir>`; `verify` exits 1 on a mismatch.
- **The remote fingerprint.** The content hash is also what a remote attach checks (sim2real `RemoteConfig.description`),
  so a core serving a different description is refused.
- **WHY a hash, not a version string:** a version is only as honest as whoever bumped it; the hash is the folder. WHY
  calibration/ is excluded: homing writes calibrated values constantly, and that must never invalidate the record of what
  the hardware is.

`HardwareInterface.from_hardware_folder(folder_or_path, backend, *, parameters=None)` is
``from_robot_description(folder.description(), backend, config=folder.robot_config(), parameters=parameters)`` with
`hw.hardware = folder`. The description stays opaque to robot_msgs.

## 4. The verbs

`robot_msgs.control.verbs`: the same functions for a CLI, a script and an agent. Each acts only through `hw.write` (a
joint-named `ServoCommand`), `hw.configure` or the data-only `hw.rezero`, and returns what it did.

| Verb | Does | Returns |
|---|---|---|
| `enable(hw, joints=None)` | position-hold at the measured position, mode `position` | the command |
| `disable(hw, joints=None)` | mode `stop` | the command |
| `brake(hw, joints=None)` | mode `brake` | the command |
| `zero(hw, joint, at=0.0)` | `hw.rezero` so the current reading equals `at` (data, no board write; not persisted) | `{joint: new offset}` |
| `jog(hw, joint, delta, *, speed)` | linear ramp at `speed` (SI per s), one write + read per `hw.period_s`, then a hold | the last `ServoState` |
| `home(hw, pose=None, *, speed, routine=None)` | `routine(hw)` when given; else ramp to `pose`, default each `ComponentSpec.home` | the routine's result / last state |
| `set_config(hw, **values)` | `hw.configure(**values)` | the read back |

`speed` has no default: a default would be an agent-picked cap (Zach's no-artificial-guards rule). Limits come from
datasheets (robotparts) and the description, checked where they live.

## 5. Freeze rule

hwc/1 is frozen by `tests/test_contract_v1.py`, which compares every contract name's qualified name, `inspect.signature`,
dataclass fields / types / defaults and the constants (`CONTRACT_VERSION`, `STATE_UNITS`, `PART_ROLES`, `COMPONENT_KINDS`,
`SAMPLE_CHANNELS`, `LOCK_FORMAT`) against `tests/fixtures/contract_v1_surface.json`. Any edit turns it red. **A change is
hwc/2 and a new PEP**, never an edit to the golden. Consumers built on hwc/1 (hardware folders, the `hwi` CLI, the
conformance suite) treat this module as read-only.

## 6. Known limits

- **One bus per description.** Both robots of this run sit on one fdcanusb each. A multi-bus cell needs hwc/2.
- **Calibration is a slot, not a mechanism.** `zero()` returns the offset; saving and reading calibrated values is later work.
- **A component is a joint servo.** Grippers, belts and cameras keep their own messages (`hw_sequence` device kinds)
  until a later version says how they map.
