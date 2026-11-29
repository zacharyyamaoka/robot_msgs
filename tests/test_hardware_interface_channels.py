"""HardwareInterface's standard channels beside read / write: status, diagnostics, metrics, logs, settings / configure.

WHY (Zach, 2026-11-28, hardware_interface_agent specs/source): "verify that we can ... read/write, configure, get diagnostics
messages, and their status (state machine state), logs ... standard channel types so we know where to look ... the standard
channels that all LK components do" (like_keras CONTRACT §8). Configure counts only as describe -> validate -> set -> read back.
"""

from __future__ import annotations

import dataclasses
import logging
import math

import numpy as np
import pytest
from dataclass_values import Value, meta, plain

from robot_msgs.control import HardwareInterface, JointTable, Servo, ServoCommand, ServoState
from robot_msgs.robot import RobotConfig
from robot_msgs.std import DiagnosticRecord, LogRecord, Metrics

TABLE = JointTable(bus="sim", joints={"hinge": Servo(can_id=11)})
CONFIG = RobotConfig.for_hardware("pendulum", TABLE, {"sim": "/dev/null"})
KEY = TABLE.key("hinge")


class Loopback:
    """Measured = commanded; `fail_reads` makes the next reads raise. Reports its live cap through `settings()`."""

    simulated = True

    def __init__(self, cfg) -> None:
        self.cfg, self.period_s, self.q, self.fail_reads, self.closed = cfg, cfg.period_s, cfg.initial_rad, 0, False

    def read(self) -> ServoState:
        if self.fail_reads:
            self.fail_reads -= 1
            raise OSError("bus timeout")
        return ServoState(name=(KEY,), position=np.array([self.q]), velocity=np.zeros(1), effort=np.zeros(1))

    def write(self, command, defines=None) -> None:
        if command.name != (KEY,):
            raise KeyError(f"no servo {command.name}")
        self.q = float(command.position[0])

    def settings(self) -> dict:
        return {"cap_nm": self.cfg.cap_nm, "period_s": self.period_s}

    def close(self) -> None:
        self.closed = True


@dataclasses.dataclass(frozen=True)
class LoopbackConfig:
    period_s: float = 0.01
    cap_nm: float = 4.0
    initial_rad: float = 0.0
    refuse_period: float | None = None

    def settings(self) -> dict:
        return {"cap_nm": Value(self.cap_nm, "N.m", low=0.0, high=4.0, source="the board's maximum_torque"),
                "period_s": Value(self.period_s, "s", low=0.0, high=0.25, source="the board watchdog")}

    def build(self, rd, config, parameters=None) -> Loopback:
        if self.refuse_period is not None and self.period_s == self.refuse_period:
            raise ValueError(f"period_s {self.period_s} is not a whole number of physics steps")
        return Loopback(self)


def built(**cfg) -> HardwareInterface:
    return HardwareInterface.from_robot_description(object(), LoopbackConfig(**cfg), config=CONFIG)


def step(hw: HardwareInterface, q: float) -> ServoState:
    hw.write(ServoCommand(name=("hinge",), position=np.array([q]), velocity=np.zeros(1)))
    return hw.read()


def test_status_walks_the_lifecycle():
    hw = built()
    assert hw.status() == "initialization"  # built, no read answered yet
    hw.read()
    assert hw.status() == "operational"
    hw.close()
    assert hw.status() == "offline"


def test_diagnostics_go_error_on_a_failed_read_and_back_to_ok():
    hw = built()
    hw.read()
    record = hw.diagnostics()
    assert isinstance(record, DiagnosticRecord) and (record.level, record.mode, record.path) == ("ok", "operational", "pendulum")
    hw.backend.fail_reads = 1
    with pytest.raises(OSError):
        hw.read()
    bad = hw.diagnostics()
    assert (bad.level, bad.code) == ("error", "ReadFailed") and "bus timeout" in bad.message
    hw.read()
    assert hw.diagnostics().level == "ok"


def test_metrics_count_every_read_write_and_error():
    hw = built()
    for k in range(5):
        step(hw, 0.01 * k)
    with pytest.raises(KeyError):
        hw.write(ServoCommand(name=("nope",), position=np.zeros(1), velocity=np.zeros(1)))
    m = hw.metrics()
    assert isinstance(m, Metrics) and m.path == "pendulum"
    assert (m["reads"], m["writes"], m["read_errors"], m["write_errors"]) == (5, 5, 0, 1)
    assert m["read_last_s"] >= 0 and m["write_mean_s"] >= 0 and m["uptime_s"] >= 0
    assert math.isnan(built().metrics()["read_last_s"])  # nothing measured yet: NaN, never a made-up 0


def test_logs_record_the_events_with_stdlib_levels():
    hw = built()
    hw.backend.fail_reads = 1
    with pytest.raises(OSError):
        hw.read()
    hw.close()
    logs = hw.logs()
    assert all(isinstance(r, LogRecord) and r.path == "pendulum" for r in logs)
    levels = [r.level for r in logs]
    assert logging.ERROR in levels and logs[-1].message == "closed"
    assert any("connected to" in r.message for r in logs)
    assert hw.logs() == logs  # reading takes nothing away


def test_configure_describe_validate_set_read_back():
    hw = built()
    described = hw.settings()
    assert set(described) == {"cap_nm", "period_s"} and meta(described["cap_nm"])["high"] == 4.0
    old = hw.backend
    assert hw.configure(cap_nm=2.5) == {"cap_nm": 2.5}  # the read back, from the running backend
    assert old.closed and hw.backend is not old and plain(hw.settings()["cap_nm"]) == 2.5
    assert hw.backend_config.cap_nm == 2.5 and hw.metrics()["configures"] == 1
    for bad in ({"cap_nm": 5.0}, {"cap_nm": -1.0}, {"gain": 1.0}, {"cap_nm": "high"}):
        with pytest.raises(ValueError):
            hw.configure(**bad)
        assert plain(hw.settings()["cap_nm"]) == 2.5  # a refusal changes nothing
    assert sum("configure refused" in r.message for r in hw.logs()) == 4


def test_a_refused_build_keeps_the_old_backend_running():
    hw = built(refuse_period=0.003)
    old = hw.backend
    with pytest.raises(ValueError, match="whole number"):
        hw.configure(period_s=0.003)
    assert hw.backend is old and not old.closed and hw.status() == "initialization"
    step(hw, 0.1)


def test_a_backend_configure_hook_is_a_runtime_set():
    class Board(Loopback):
        def configure(self, **values):
            self.cfg = dataclasses.replace(self.cfg, **values)

    @dataclasses.dataclass(frozen=True)
    class BoardConfig(LoopbackConfig):
        def build(self, rd, config, parameters=None):
            return Board(self)

    hw = HardwareInterface.from_robot_description(object(), BoardConfig(), config=CONFIG)
    board = hw.backend
    assert hw.configure(cap_nm=1.0) == {"cap_nm": 1.0} and hw.backend is board  # no rebuild


def test_nothing_declared_nothing_configurable():
    hw = HardwareInterface(TABLE, backend=Loopback(LoopbackConfig()))
    assert hw.settings() == {}
    with pytest.raises(ValueError, match="declares no settings"):
        hw.configure(cap_nm=1.0)


def test_backend_hooks_answer_status_and_diagnostics():
    from robot_msgs.std import Header

    class Faulted(Loopback):
        def status(self):
            return "maintenance"

        def diagnostics(self):
            return DiagnosticRecord(header=Header(), path="pendulum.can11", level="error", code="MoteusFault.33",
                                    mode="maintenance")

    hw = HardwareInterface(TABLE, backend=Faulted(LoopbackConfig()))
    assert hw.status() == "maintenance" and hw.diagnostics().code == "MoteusFault.33"


def test_read_and_write_return_exactly_what_the_backend_does():
    hw = built()
    state = step(hw, 0.3)
    assert state.name == ("hinge",) and float(state.position[0]) == 0.3
    assert hw.write(ServoCommand(name=("hinge",), position=np.array([0.1]), velocity=np.zeros(1))) is None
