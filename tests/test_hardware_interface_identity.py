"""HardwareInterface's additive hwc/1 surface: identity(), from_hardware_folder, last_read_wall_s, rezero.

Additive only: ServoState / Header are unchanged (sim2real's goldens stay bit-identical), and every existing constructor
still works with `hw.hardware is None`.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
from test_hardware_folder import FIXTURE
from test_hardware_interface_channels import CONFIG, Loopback, LoopbackConfig, built

from robot_msgs.control import HardwareInterface, ServoState, load_hardware_folder


class TwoJointBackend:
    """Measured = commanded on whatever servo keys the table built it with."""

    simulated, period_s = True, 0.01

    def __init__(self, table) -> None:
        self.q = {key: 0.0 for key in table.addresses()}

    def read(self) -> ServoState:
        keys = tuple(self.q)
        return ServoState(name=keys, position=np.array([self.q[k] for k in keys]))

    def write(self, command, defines=None) -> None:
        for key, value in zip(command.name, command.position, strict=True):
            self.q[key] = float(value)


@dataclasses.dataclass(frozen=True)
class TwoJointConfig:
    def build(self, rd, config, parameters=None) -> TwoJointBackend:
        return TwoJointBackend(config.joints)


def test_identity_echoes_the_table_and_is_hash_free_without_a_folder():
    hw = built()
    assert hw.hardware is None
    identity = hw.identity()
    assert identity["contract"] == "hwc/1" and identity["robot"] == "pendulum" and identity["bus"] == "sim"
    assert identity["joints"] == {"hinge": {"can_id": 11, "sign": 1.0, "offset_rad": 0.0}}
    assert identity["description_hash"] == ""
    assert "boards" not in identity


def test_from_hardware_folder_sets_hardware_and_identity_carries_its_hash():
    folder = load_hardware_folder(FIXTURE)
    hw = HardwareInterface.from_hardware_folder(FIXTURE, TwoJointConfig(), parameters={"k": 1})
    assert hw.hardware is not None and hw.hardware.content_hash == folder.content_hash
    assert hw.description == {"name": "two_joint", "nominal": True} and hw.parameters == {"k": 1}
    assert hw.config.name == "two_joint" and hw.joint_names == ("shoulder", "slide")
    identity = hw.identity()
    assert identity["description_hash"] == folder.content_hash
    assert identity["bus"] == "fdcanusb:TESTBUS"
    assert identity["joints"]["slide"] == {"can_id": 2, "sign": -1.0, "offset_rad": 0.1}
    # a loaded folder is taken as is
    again = HardwareInterface.from_hardware_folder(folder, TwoJointConfig())
    assert again.hardware is folder


def test_a_backends_own_identity_wins():
    class Board(Loopback):
        def identity(self):
            return {"bus": "fdcanusb:REAL", "boards": {"hinge": {"uuid_prefix": "e68d08fb", "firmware": "1.1.2"}}}

    @dataclasses.dataclass(frozen=True)
    class BoardConfig(LoopbackConfig):
        def build(self, rd, config, parameters=None):
            return Board(self)

    hw = HardwareInterface.from_robot_description(object(), BoardConfig(), config=CONFIG)
    identity = hw.identity()
    assert identity["bus"] == "fdcanusb:REAL" and identity["contract"] == "hwc/1"
    assert identity["boards"] == {"hinge": {"uuid_prefix": "e68d08fb", "firmware": "1.1.2"}}


def test_last_read_wall_s_is_stamped_by_each_successful_read_only():
    hw = built()
    assert hw.last_read_wall_s is None
    before = time.time()
    state = hw.read()
    first = hw.last_read_wall_s
    assert first is not None and before <= first <= time.time()
    assert not hasattr(state, "last_read_wall_s")  # ServoState unchanged
    hw.backend.fail_reads = 1
    try:
        hw.read()
    except OSError:
        pass
    assert hw.last_read_wall_s == first


def test_rezero_swaps_the_table_and_config_and_logs_it():
    hw = built()
    assert float(hw.read().position[0]) == 0.0
    hw.rezero({"hinge": 0.5})
    assert hw.joints.joints["hinge"].offset_rad == 0.5 and hw.config.joints.joints["hinge"].offset_rad == 0.5
    assert float(hw.read().position[0]) == 0.5
    assert hw.identity()["joints"]["hinge"]["offset_rad"] == 0.5
    assert "rezeroed" in hw.logs()[-1].message
