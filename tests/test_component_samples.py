"""The live stream of a HardwareInterface as `Sample` rows (hwc/1): every row carries unit, frame, stamp and age.

Built on test_hardware_interface_channels' loopback (one `hinge` joint whose backend config declares `cap_nm` and `period_s`).
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from test_hardware_interface_channels import built

from robot_msgs.control import (
    CONTRACT_VERSION,
    STATE_UNITS,
    HardwareInterface,
    JointTable,
    Sample,
    Servo,
    ServoState,
    components,
    samples,
)


def test_contract_version_and_state_units():
    assert CONTRACT_VERSION == "hwc/1"
    assert STATE_UNITS["revolute"]["position"] == "rad" and STATE_UNITS["revolute"]["effort"] == "N·m"
    assert STATE_UNITS["prismatic"]["position"] == "m" and STATE_UNITS["prismatic"]["effort"] == "N"
    assert set(STATE_UNITS["revolute"]) == set(STATE_UNITS["prismatic"])


def test_every_state_row_has_a_unit_frame_stamp_and_age():
    hw = built()
    before = time.time()
    rows = samples(hw)
    state = [row for row in rows if row.channel == "state"]
    assert {row.field for row in state} == {"position", "velocity", "effort"}  # what the loopback measures
    for row in state:
        assert isinstance(row, Sample) and row.component == "hinge"
        assert row.unit == STATE_UNITS["revolute"][row.field]
        assert row.frame == "hinge" and isinstance(row.stamp, float)
        assert row.wall_s == hw.last_read_wall_s and row.wall_s >= before
        assert row.age_s(time.time()) >= 0.0
    assert components(hw) == ("hinge",)


def test_config_rows_carry_the_declared_value_units_and_ranges():
    hw = built()
    config = {row.field: row for row in samples(hw) if row.channel == "config"}
    assert set(config) == {"cap_nm", "period_s"}
    assert (config["cap_nm"].value, config["cap_nm"].unit, config["cap_nm"].low, config["cap_nm"].high) == (4.0, "N.m", 0.0, 4.0)
    assert (config["period_s"].unit, config["period_s"].high) == ("s", 0.25)
    assert config["cap_nm"].component == hw.path


def test_status_dx_logs_and_identity_rows():
    hw = built()
    now = time.time()
    rows = samples(hw, now=now)
    by_channel: dict[str, list[Sample]] = {}
    for row in rows:
        by_channel.setdefault(row.channel, []).append(row)
    assert set(by_channel) == {"state", "config", "status", "dx", "logs", "identity"}
    assert [(r.field, r.value) for r in by_channel["status"]] == [("mode", "operational")]  # samples() read once
    assert {r.field for r in by_channel["dx"]} == {"level", "message"}
    logs = {r.field: r.value for r in by_channel["logs"]}
    assert logs["count"] == len(hw.logs()) and isinstance(logs["last"], str)
    identity = {(r.component, r.field): r.value for r in by_channel["identity"]}
    assert identity[(hw.path, "contract")] == "hwc/1"
    assert identity[("hinge", "can_id")] == 11
    for row in rows:
        if row.channel != "state":
            assert row.wall_s == now and row.age_s(now) == 0.0


def test_a_prismatic_component_reports_metres_and_its_range(tmp_path):
    from robot_msgs.control import load_hardware_folder
    from test_hardware_folder import FIXTURE

    folder = load_hardware_folder(FIXTURE)

    class TwoJoint:
        simulated, period_s = True, 0.01

        def read(self):
            table = folder.robot_config().joints
            return ServoState(name=tuple(table.key(n) for n in table.names), position=np.zeros(2))

        def write(self, command, defines=None):
            return None

    hw = HardwareInterface(folder.robot_config().joints, backend=TwoJoint())
    hw.hardware = folder
    slide = {row.field: row for row in samples(hw) if row.channel == "state" and row.component == "slide"}
    assert slide["position"].unit == "m" and (slide["position"].low, slide["position"].high) == (0.0, 0.2)
    assert slide["position"].frame == "slide"
    shoulder = [row for row in samples(hw) if row.channel == "state" and row.component == "shoulder"]
    assert shoulder[0].unit == "rad" and shoulder[0].frame == "shoulder"


def test_sample_validates_its_channel_and_computes_age():
    row = Sample("hinge", "state", "position", 0.5, "rad", "hinge", stamp=1.0, wall_s=10.0)
    assert row.age_s(12.5) == pytest.approx(2.5) and row.low is None and row.high is None
    with pytest.raises(ValueError, match="channel"):
        Sample("hinge", "telemetry", "position", 0.5, "rad", "hinge", stamp=1.0, wall_s=10.0)


def test_a_table_only_interface_streams_revolute_units():
    class One:
        simulated, period_s = False, 0.01

        def read(self):
            return ServoState(name=("7",), position=np.array([0.1]), fault=np.array([0]))

        def write(self, command, defines=None):
            return None

    hw = HardwareInterface(JointTable(joints={"j": Servo(can_id=7)}), backend=One())
    state = {row.field: row for row in samples(hw) if row.channel == "state"}
    assert state["position"].unit == "rad" and state["fault"].value == 0 and state["fault"].unit == ""
    assert not math.isnan(state["position"].stamp)
