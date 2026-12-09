"""HardwareInterface — the thin box a script talks to: joint-named `ServoCommand` in, joint-named `ServoState` out, on sim or real.

    hw = HardwareInterface(UR5E, backend="sim")           # the one-line switch: backend="real" on the rig
    controller.submit(sequence)
    state = hw.read()
    while controller.status == "executing":
        tick = controller.tick(state, hw.period_s)
        hw.write(tick.command, tick.defines)
        state = hw.read()
    state.truth                             # GroundTruth on sim, None on real

WHY no middleware (Zach, Daily Note 2026-11-28): "We pass the command seq straight into the command seq controller
and tick it; that will send the ServoCommands to the HardwareInterface. From the arm you can read back the servo state and you
are good!" The HardwareInterface is the `JointTable` (name <-> servo key, sign, offset; robot_sdk docs/joint_controllers_arm.html
P1) in front of a backend; it owns no thread, no clock and no port. like_keras can wrap it as a component later;
a script needs nothing but this.

- An `HardwareDeployment` names one robot: its `JointTable` and, per backend name (``"sim"``, ``"real"``), a factory
  `(table, **options) -> HardwareBackend`. robot_msgs never imports a simulator or a bus driver: the deployment's owner passes them
  in (the layer rule), so a UR5e deployment lives beside its plant, not here.
- An `HardwareBackend` speaks servo keys (``"<bus>#<can_id>"``, `JointTable.addresses()`): `read()` a `ServoState`,
  `write(command, defines)`; `period_s` is its loop period and `simulated` says whether it may carry truth.
- Connecting to one concrete deployment (Zach, Daily Note 2026-11-28: "you get like a HardwareInterface to a Particular
  Deployment"): ``HardwareInterface.from_robot_description(rd, MujocoConfig(), config=robot_config, parameters=twin_values)``.
  The `BackendConfig` (a frozen dataclass per backend: how a run happens) builds the backend from the robot's description `rd`
  (nominal values), its `RobotConfig` (this copy's `JointTable` and transports) and `parameters` (a twin's calibrated values,
  or `None` for the nominal ones). robot_msgs owns only that protocol; the simulators and bus drivers that implement it live
  downstream (sim2real, a rack driver), so the dependency arrow still points from them to here.
- The HardwareInterface maps both ways through the table and enforces one rule: a backend that is not `simulated` never hands a
  `GroundTruth` upward (`ServoState.truth` is `None` on real, always), so a test that asserts on truth cannot pass on
  real by accident.
- Beside `read` / `write`, every interface answers the standard channels of like_keras CONTRACT §8, by the same names on every
  backend, so a script, a camera and a servo are read in the same places: `status()` (the lifecycle mode: initialization /
  operational / maintenance / offline), `diagnostics()` (a `DiagnosticRecord`), `metrics()` (a `Metrics`), `logs()` (the
  `LogRecord`s it emitted), and `settings()` / `configure(**values)` (describe -> validate -> set -> read back). A backend may
  answer any of them itself (a `status()`, `diagnostics()`, `settings()` or `configure()` method: device-level content such as
  a board's fault); else the interface answers from what it saw (interface-level). They never change what `read` / `write` do.
- Hardware component contract v1 (hwc/1, PEP 0003; additive, nothing above changed): `from_hardware_folder(folder, backend)`
  connects to a robot's hardware folder and keeps it as `.hardware`; `identity()` answers who is on the other end (a
  backend's own `identity()` wins); `last_read_wall_s` is the host clock of the newest successful read (ServoState and Header
  are untouched, so recorded goldens stay bit-identical); `rezero(homed)` swaps in the homed zero, data only.
"""

from __future__ import annotations

import collections
import dataclasses
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from dataclass_values import Value, meta, plain

from robot_msgs.control.joint_table import JointTable
from robot_msgs.control.servo_command import ServoCommand
from robot_msgs.control.servo_state import ServoState
from robot_msgs.std import DiagnosticRecord, Header, LogRecord, Metrics
from robot_msgs.std.diagnostic_record import MODES

if TYPE_CHECKING:
    from robot_msgs.robot import RobotConfig

# WHY HardwareInterface and not Arm (Zach, Daily Note 2026-11-28): "I want the type though to not be Arm, but instead be
# HardwareInterface. Arm is just like a semantic meaning, don't mix into the back end implementation... Arm is not gonna
# scale to Hand, Cell, etc." The same type fronts an arm, a hand, a rack station or a whole cell (a combined JointTable).


@runtime_checkable
class HardwareBackend(Protocol):
    """What drives the servos behind an HardwareInterface: a MuJoCo plant, a moteus bus, a vendor SDK. Servo-keyed both ways."""

    simulated: bool
    period_s: float

    def read(self) -> ServoState: ...

    def write(self, command: ServoCommand, defines: Mapping[str, float] | None = None) -> Any: ...


@runtime_checkable
class BackendConfig(Protocol):
    """How a run happens on one backend, as a frozen dataclass (``MujocoConfig(physics_dt_s=...)``, ``RealConfig(adapter=...)``):
    `build(rd, config, parameters)` returns the `HardwareBackend` for robot description `rd`, robot copy `config` (a `RobotConfig`)
    and `parameters` (calibrated values, or `None` for the description's nominal ones).

    WHY one config type per backend, the config selecting it (Zach, Daily Note 2026-11-28, pick P2): a timestep means nothing to a
    real board and an adapter serial nothing to MuJoCo, so each backend's knobs stay its own, and switching backend is switching
    one value. WHY `parameters` beside `rd` and not written into it (the same note): the description holds the nominal values
    every copy shares, the twin the calibrated values of this copy; a backend composes the two, never edits the description."""

    def build(self, rd: Any, config: RobotConfig, parameters: Any = None) -> HardwareBackend: ...


# WHY bounded: a long-running core logs for days; the channel is a tail of recent events, not a recording (like_keras records).
LOG_RECORDS_KEPT = 1000


class BackendUnavailable(RuntimeError):
    """A deployment's backend cannot be opened here (no hardware, no driver, refused on purpose)."""


@dataclass(frozen=True)
class HardwareDeployment:
    """One robot: `name`, its `JointTable`, and per backend name a factory `(table, **options) -> HardwareBackend`."""

    name: str
    joints: JointTable
    backends: Mapping[str, Callable[..., HardwareBackend]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.joints, JointTable):
            raise TypeError(
                f"HardwareDeployment.joints must be a JointTable, got {type(self.joints).__name__}"
            )
        object.__setattr__(self, "backends", dict(self.backends))


class HardwareInterface:
    """A deployment opened on one backend: `read()` / `write()` joint-named; see the module docstring.

    `HardwareInterface(deployment, backend="sim", **options)` builds the backend from the deployment (`options` go to its factory:
    the simulated world, a seed; give every backend the same ones so the switch stays one word);
    `HardwareInterface(table, backend=<an HardwareBackend>)` takes one directly (a test's loopback, a backend you built yourself).
    """

    def __init__(
        self,
        deployment: HardwareDeployment | JointTable,
        backend: str | HardwareBackend = "sim",
        **options: Any,
    ) -> None:
        if isinstance(deployment, HardwareDeployment):
            table = deployment.joints
            self.name = deployment.name
        elif isinstance(deployment, JointTable):
            table = deployment
            self.name = ""
        else:
            raise TypeError(
                f"HardwareInterface takes an HardwareDeployment or a JointTable, got {type(deployment).__name__}"
            )
        if isinstance(backend, str):
            if not isinstance(deployment, HardwareDeployment):
                raise TypeError(
                    "a backend named by a string needs an HardwareDeployment (a JointTable has no backends)"
                )
            factories = deployment.backends
            if backend not in factories:
                raise KeyError(
                    f"deployment {deployment.name!r} has no backend {backend!r}; it has {sorted(factories)}"
                )
            self.backend_name = backend
            built = factories[backend](table, **options)
        else:
            if options:
                raise TypeError(
                    f"options {sorted(options)} go to a named backend's factory, not to a built backend"
                )
            self.backend_name = type(backend).__name__
            built = backend
        if not isinstance(built, HardwareBackend):
            raise TypeError(
                f"backend {self.backend_name!r} is not an HardwareBackend (read, write, period_s, simulated)"
            )
        self.joints = table
        self.backend = built
        # what from_robot_description connected it to; None when built from a deployment or a table directly
        self.description: Any = None
        self.backend_config: BackendConfig | None = None
        self.config: RobotConfig | None = None
        self.parameters: Any = None
        # hwc/1: the HardwareFolder from_hardware_folder connected to (None otherwise), and the host wall clock of the newest
        # successful read() (None before one). WHY on the interface and not in ServoState: adding a field to the message
        # would change every recorded golden; the receive time is the interface's knowledge, not the sample's.
        self.hardware: Any = None
        self.last_read_wall_s: float | None = None
        # the standard channels' bookkeeping (status / diagnostics / metrics / logs); read() / write() only count
        self._opened = time.monotonic()
        self._closed = self._configuring = False
        self._fault: tuple[str, BaseException] | None = None
        self._counts = {"reads": 0, "writes": 0, "read_errors": 0, "write_errors": 0, "configures": 0}
        self._seconds = {"read": [0.0, 0.0], "write": [0.0, 0.0]}  # [last, total]
        self._logs: collections.deque[LogRecord] = collections.deque(maxlen=LOG_RECORDS_KEPT)
        self._log(logging.INFO, f"opened on {self.backend_name}")

    @classmethod
    def from_robot_description(
        cls,
        rd: Any,
        backend: BackendConfig,
        *,
        config: RobotConfig | None = None,
        parameters: Any = None,
    ) -> HardwareInterface:
        """A HardwareInterface to one concrete deployment: robot `rd`, copy `config`, on the backend `backend` selects.

            hw = HardwareInterface.from_robot_description(rd, MujocoConfig(), config=PENDULUM_CAN11, parameters=fitted.parameters)

        `config` None takes ``rd.robot_config`` (an attribute, or a method called with no arguments) when rd carries one, and
        refuses otherwise: a connection is to one copy, never to "a robot" in general. `parameters` None means the description's
        nominal values. The interface keeps all four (`.description`, `.backend_config`, `.config`, `.parameters`), so what it is
        connected to is always readable from it.

        WHY a classmethod mirroring sim2real's ``RobotTwin.from_robot_description(rd)`` (Zach, Daily Note 2026-11-28: "sim2real
        first connects to it with a nominal robottwin then [calibrates], as sim2real lives on top of this"): generate, connect,
        calibrate. robot_msgs imports no description package and no backend; it reads `rd` only through the backend config.
        """
        if not isinstance(backend, BackendConfig):
            raise TypeError(
                f"from_robot_description takes a BackendConfig (a config with build(rd, config, parameters)), got {type(backend).__name__}"
            )
        if config is None:
            found = getattr(rd, "robot_config", None)
            config = found() if callable(found) else found
            if config is None:
                raise TypeError(
                    f"from_robot_description needs config=<RobotConfig>: {type(rd).__name__} carries no robot_config, and a "
                    "HardwareInterface connects to one robot copy (its JointTable and transports), never to a robot in general"
                )
        from robot_msgs.robot import RobotConfig  # noqa: PLC0415  WHY lazy: robot.RobotConfig reads control's JointTable

        if not isinstance(config, RobotConfig):
            raise TypeError(f"config must be a robot_msgs.robot.RobotConfig, got {type(config).__name__}")
        built = backend.build(rd, config, parameters)
        if not isinstance(built, HardwareBackend):
            close = getattr(built, "close", None)
            if callable(close):
                close()
            raise TypeError(
                f"{type(backend).__name__}.build returned {type(built).__name__}, not an HardwareBackend (read, write, period_s, simulated)"
            )
        hw = cls(config.joints, backend=built)
        hw.name, hw.backend_name = config.name, type(backend).__name__
        hw.description, hw.backend_config, hw.config, hw.parameters = rd, backend, config, parameters
        # WHY re-path: __init__'s "opened" record was written before the copy's name was known
        hw._logs = collections.deque((r.replace(path=hw.path) for r in hw._logs), maxlen=LOG_RECORDS_KEPT)
        hw._log(logging.INFO, f"connected to {getattr(rd, 'name', type(rd).__name__)!r} as {config.name!r} on {backend!r}")
        return hw

    @classmethod
    def from_hardware_folder(
        cls,
        folder_or_path: Any,
        backend: BackendConfig,
        *,
        parameters: Any = None,
    ) -> HardwareInterface:
        """A HardwareInterface to the robot a hardware folder describes (hwc/1, PEP 0003):
        ``from_robot_description(folder.description(), backend, config=folder.robot_config(), parameters=parameters)``,
        with the folder kept as `.hardware`.

            hw = HardwareInterface.from_hardware_folder("/.../hardware/pendulum_can11", MujocoConfig())

        `folder_or_path` is a loaded `HardwareFolder` (taken as is) or a path (loaded and verified: a stale lock refuses with
        LockMismatch). The description stays opaque here: only the backend reads it."""
        from robot_msgs.control.hardware_folder import HardwareFolder, load_hardware_folder  # noqa: PLC0415

        folder = folder_or_path if isinstance(folder_or_path, HardwareFolder) else load_hardware_folder(folder_or_path)
        hw = cls.from_robot_description(folder.description(), backend, config=folder.robot_config(), parameters=parameters)
        hw.hardware = folder
        hw._log(logging.INFO, f"hardware folder {folder.hardware.name!r} {folder.hardware.version} {folder.content_hash}")
        return hw

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.joints.names

    @property
    def period_s(self) -> float:
        return float(self.backend.period_s)

    @property
    def simulated(self) -> bool:
        return bool(self.backend.simulated)

    def read(self) -> ServoState:
        """The backend's newest sample, joint-named and in the joint frame; `truth` only when simulated."""
        started = time.perf_counter()
        try:
            state = self.joints.to_joints(self.backend.read())
        except Exception as error:
            self._failed("read", error)
            raise
        self._done("read", started)
        self.last_read_wall_s = time.time()
        if not self.simulated and state.truth is not None:
            # WHY strip, not raise: the guarantee is about what a caller sees, and a real driver that copies a field
            # through must not stop the arm. The test suite pins that it is stripped.
            state = state.replace(truth=None)
        return state

    def write(self, command: ServoCommand, defines: Mapping[str, float] | None = None) -> Any:
        """Send a joint-named `command` (and `defines`, joint -> position this tick) to the servos it names."""
        servo_defines = None
        if defines:
            servo_defines = {}
            for joint, value in defines.items():
                servo = self.joints.joints[joint]
                servo_defines[self.joints.key(joint)] = servo.sign * (
                    float(value) - servo.offset_rad
                )
        started = time.perf_counter()
        try:
            result = self.backend.write(self.joints.to_servos(command), servo_defines)
        except Exception as error:
            self._failed("write", error)
            raise
        self._done("write", started)
        return result

    def close(self) -> None:
        """Close the backend when it has a `close()`."""
        if not self._closed:
            self._closed = True
            self._log(logging.INFO, "closed")
        close = getattr(self.backend, "close", None)
        if callable(close):
            close()

    # ------------------------------------------------------------ hwc/1 additions (PEP 0003)

    def identity(self) -> dict[str, Any]:
        """Who is on the other end: ``{"contract": "hwc/1", "robot", "bus", "joints": {name: {can_id, sign, offset_rad}},
        "description_hash"}`` from the table and the hardware folder (``""`` without one), with the backend's own
        `identity()` merged over it when it has one (a real board reports its ``boards``: uuid, firmware). WHY the backend
        wins: what the board says it is outranks what the folder expected; a check compares the two."""
        from robot_msgs.control.component import CONTRACT_VERSION  # noqa: PLC0415

        buses = [bus for bus, _ in self.joints.addresses().values() if bus is not None]
        found: dict[str, Any] = {
            "contract": CONTRACT_VERSION,
            "robot": self.path,
            "bus": self.hardware.hardware.bus if self.hardware is not None else (buses[0] if buses else ""),
            "joints": {name: {"can_id": servo.can_id, "sign": servo.sign, "offset_rad": servo.offset_rad}
                       for name, servo in self.joints.joints.items()},
            "description_hash": self.hardware.content_hash if self.hardware is not None else "",
        }
        hook = getattr(self.backend, "identity", None)
        if callable(hook):
            found.update(dict(hook()))
        return found

    def rezero(self, homed: Mapping[str, float]) -> None:
        """Swap in the homed zero: the table (and the RobotConfig, when connected through one) `.with_zero(homed)`.

        Data only, no backend call: the backend speaks servo keys, which a zero does not change."""
        self.joints = self.joints.with_zero(homed)
        if self.config is not None:
            self.config = self.config.with_zero(homed)
        self._log(logging.INFO, f"rezeroed {dict(homed)}")

    # ------------------------------------------------------------ the standard channels (like_keras CONTRACT §8)

    @property
    def path(self) -> str:
        """What the channels' records name as their `path`: the robot copy's name, else the backend's."""
        return self.name or self.backend_name

    def status(self) -> str:
        """The lifecycle mode (`DiagnosticRecord.mode`): ``"offline"`` once closed, ``"maintenance"`` while `configure` runs,
        else the backend's own `status()` when it has one, else ``"initialization"`` until the first read answered and
        ``"operational"`` after. WHY the first read and not the build: a backend that builds but never answers is not up
        (ros2_control: a component is active only once it exchanges data)."""
        if self._closed:
            return "offline"
        if self._configuring:
            return "maintenance"
        hook = getattr(self.backend, "status", None)
        if callable(hook):
            mode = str(hook())
            if mode not in MODES:
                raise ValueError(f"{type(self.backend).__name__}.status() returned {mode!r}, not one of {MODES}")
            return mode
        return "operational" if self._counts["reads"] else "initialization"

    def diagnostics(self) -> DiagnosticRecord:
        """How this interface is doing now. The backend's own `diagnostics()` (a `DiagnosticRecord`: device-level, a board's
        fault or temperature) when it has one; else interface-level: ``error`` with ``ReadFailed`` / ``WriteFailed`` while the
        newest read or write raised (until one succeeds again), ``ok`` otherwise."""
        hook = getattr(self.backend, "diagnostics", None)
        if callable(hook) and not self._closed:
            record = hook()
            if not isinstance(record, DiagnosticRecord):
                raise TypeError(f"{type(self.backend).__name__}.diagnostics() returned {type(record).__name__}, not a DiagnosticRecord")
            return record
        level, code, message = "ok", "", ""
        if self._closed:
            message = "closed"
        elif self._fault is not None:
            op, error = self._fault
            level, code, message = "error", f"{op.capitalize()}Failed", f"{op}() raised {type(error).__name__}: {error}"
        elif not self._counts["reads"]:
            message = "built; no read answered yet"
        return DiagnosticRecord(header=Header(stamp=time.time()), path=self.path, level=level, code=code, message=message,
                                mode=self.status(), uptime_s=time.monotonic() - self._opened)

    def metrics(self) -> Metrics:
        """Counts and timings since it opened: reads, writes, their errors, configures, the last and mean read / write
        time (s) and the uptime (s). NaN for a time nothing measured yet."""
        values: dict[str, float] = {name: float(count) for name, count in self._counts.items()}
        for op, (last, total) in self._seconds.items():
            n = self._counts[f"{op}s"]
            values[f"{op}_last_s"] = last if n else float("nan")
            values[f"{op}_mean_s"] = total / n if n else float("nan")
        values["uptime_s"] = time.monotonic() - self._opened
        return Metrics.from_mapping(values, header=Header(stamp=time.time()), path=self.path)

    def logs(self) -> tuple[LogRecord, ...]:
        """The `LogRecord`s this interface emitted (opened, connected, configured or refused, a read / write that raised,
        closed), oldest first; the newest `LOG_RECORDS_KEPT`. Reading them takes nothing away."""
        return tuple(self._logs)

    def settings(self) -> dict[str, Any]:
        """Describe: what `configure` may set, name -> current value. Declared by the `BackendConfig`'s `settings()` (a
        mapping name -> value; a dataclass_values `Value` carries its unit and its declared range: low / high / choices),
        the current value read from the running backend's own `settings()` when it has one. Empty when nothing is declared
        (a backend config without `settings()`, an interface built from a table): nothing is configurable then."""
        if self.backend_config is None:
            return {}
        declare = getattr(self.backend_config, "settings", None)
        if not callable(declare):
            return {}
        declared = dict(declare())
        live = getattr(self.backend, "settings", None)
        live = dict(live()) if callable(live) else {}
        return {name: _revalued(value, live[name]) if name in live else value for name, value in declared.items()}

    def configure(self, **values: Any) -> dict[str, Any]:
        """Validate -> set -> read back, and return the read back (name -> value as the running backend reports it).

        Refused (ValueError, nothing changed, a warning in `logs()`) when a name is not in `settings()` or a value is outside
        its declared range or choices. Set: the backend's own `configure(**values)` when it has one (a runtime write, e.g. a
        board register); else a rebuild, like_keras's "a change is a rebuild": ``dataclasses.replace(backend_config, ...)``
        built on the same description, copy and parameters, the new backend built BEFORE the old one closes, so a refused
        build leaves the old one running. A rebuild starts the plant from its initial state. Read back: `settings()` again;
        a value that does not read back as set raises RuntimeError."""
        if self._closed:
            raise ValueError("configure() on a closed HardwareInterface")
        if not values:
            raise ValueError("configure() needs at least one name=value")
        declared = self.settings()
        try:
            if not declared:
                raise ValueError(f"{type(self.backend_config).__name__ if self.backend_config is not None else 'this interface'} "
                                 "declares no settings: nothing on it is configurable")
            unknown = sorted(set(values) - set(declared))
            if unknown:
                raise ValueError(f"no setting {unknown} on {self.path!r}; its settings are {sorted(declared)}")
            checked = {name: _checked(name, declared[name], value) for name, value in values.items()}
        except ValueError as error:
            self._log(logging.WARNING, f"configure refused: {error}")
            raise
        hook = getattr(self.backend, "configure", None)
        self._configuring = True
        try:
            if callable(hook):
                hook(**checked)
            else:
                self._rebuild(checked)
        except Exception as error:
            self._log(logging.WARNING, f"configure refused by the backend: {type(error).__name__}: {error}")
            raise ValueError(f"configure({checked}) refused by {self.backend_name}: {error}") from error
        finally:
            self._configuring = False
        now = self.settings()
        read_back = {name: plain(now[name]) for name in checked}
        differ = {name: (checked[name], read_back[name]) for name in checked if read_back[name] != checked[name]}
        if differ:
            self._log(logging.ERROR, f"configure did not read back: {differ} (set, read)")
            raise RuntimeError(f"configure on {self.path!r} did not read back as set: {differ} (set, read)")
        self._counts["configures"] += 1
        self._log(logging.INFO, f"configured {read_back} ({'runtime' if callable(hook) else 'rebuilt from ' + type(self.backend_config).__name__})")
        return read_back

    def _rebuild(self, checked: Mapping[str, Any]) -> None:
        if self.backend_config is None or self.config is None:
            raise ValueError("a rebuild needs the BackendConfig and RobotConfig from_robot_description recorded")
        new_config = dataclasses.replace(self.backend_config, **checked)
        built = new_config.build(self.description, self.config, self.parameters)
        if not isinstance(built, HardwareBackend):
            close = getattr(built, "close", None)
            if callable(close):
                close()
            raise TypeError(f"{type(new_config).__name__}.build returned {type(built).__name__}, not an HardwareBackend")
        old, self.backend, self.backend_config = self.backend, built, new_config
        close = getattr(old, "close", None)
        if callable(close):
            close()

    def _log(self, level: int, message: str) -> None:
        self._logs.append(LogRecord(header=Header(stamp=time.time()), path=self.path, tick=self._counts["reads"], level=level,
                                    message=message))

    def _done(self, op: str, started: float) -> None:
        elapsed = time.perf_counter() - started
        self._counts[f"{op}s"] += 1
        seconds = self._seconds[op]
        seconds[0], seconds[1] = elapsed, seconds[1] + elapsed
        self._fault = None

    def _failed(self, op: str, error: BaseException) -> None:
        self._counts[f"{op}_errors"] += 1
        self._fault = (op, error)
        self._log(logging.ERROR, f"{op}() raised {type(error).__name__}: {error}")

    def __enter__(self) -> HardwareInterface:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"HardwareInterface({self.name or 'table'!r}, backend={self.backend_name!r}, joints={list(self.joint_names)})"


def _checked(name: str, declared: Any, value: Any) -> Any:
    """`value` as the declared setting's type, inside its declared range / choices (dataclass_values does the check)."""
    if isinstance(declared, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name}={value!r}: a bool setting")
        return value
    kind = type(plain(declared))
    try:
        raw = kind(value) if kind in (int, float) and not isinstance(value, bool) else value
    except (TypeError, ValueError):
        raise ValueError(f"{name}={value!r}: a {kind.__name__} setting") from None
    if not isinstance(raw, kind):
        raise ValueError(f"{name}={value!r}: a {kind.__name__} setting")
    found = meta(declared)
    if found:
        try:
            Value(raw, found["unit"], low=found["low"], high=found["high"], choices=found["choices"])
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
    return raw


def _revalued(declared: Any, live: Any) -> Any:
    """The live value carrying the declared one's unit and range (so a described setting is one value, read live)."""
    found = meta(declared)
    if not found or isinstance(live, bool) or live is None:
        return live
    unit = found.pop("unit")
    return Value(type(plain(declared))(live), unit, **found)


__all__ = ["HardwareInterface", "HardwareBackend", "HardwareDeployment", "BackendConfig", "BackendUnavailable"]
