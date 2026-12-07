"""Coded events: a LogRecord with a code + args + text, carried in header.meta so the wire layout never changes.

WHY these tests: like_keras derives the cross-process layout from LogRecord's dataclass fields (its CONTRACT §7.1)
and pins it in frozen golden hashes; an event must add meaning without adding a field. So the layout test below is
the same golden as test_log_diagnostics_metrics.py, and the round trips prove an old record (no code) still loads.
"""

import dataclasses
import json
import logging

import pytest

from robot_msgs.std import Header, LogRecord
from robot_msgs.std.log_record import EVENT_ARG_PREFIX, EVENT_CODE_KEY, event_meta

STAMP = Header(stamp=1_765_100_000.25, meta={"origin": "rig"})


def test_an_event_adds_no_field():
    assert [field.name for field in dataclasses.fields(LogRecord)] == ["header", "path", "tick", "level", "message"]


def test_event_carries_code_args_and_text():
    record = LogRecord.event("rezero", "J14 re-zeroed at -169.85 deg", path="rig.arm", tick=7, header=STAMP,
                             joint=14, deg=-169.85, homed=True, board="can_14")
    assert record.code == "rezero" and record.is_event
    assert record.args == {"joint": "14", "deg": "-169.85", "homed": "true", "board": "can_14"}
    assert float(record.args["deg"]) == -169.85
    assert record.message == "J14 re-zeroed at -169.85 deg" and record.level == logging.INFO
    assert record.header.meta["origin"] == "rig"  # the producer's own meta is kept
    assert record.header.stamp == STAMP.stamp


def test_event_round_trips_through_json():
    record = LogRecord.event("jtc.collision", "collision on W2", path="cell.jtc", level=logging.ERROR, header=STAMP,
                             joint="W2", residual_nm=3.25)
    again = LogRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    assert again == record
    assert (again.code, again.args, again.level) == ("jtc.collision", {"joint": "W2", "residual_nm": "3.25"}, 40)


def test_a_plain_log_line_is_not_an_event():
    record = LogRecord(header=STAMP, path="cell.jtc", tick=1, level=logging.ERROR, message="oops")
    assert (record.code, record.args, record.is_event) == ("", {}, False)


def test_an_old_record_without_a_code_still_loads():
    # the exact JSON a pre-event writer produced (test_log_diagnostics_metrics' golden shape)
    old = {"header": {"stamp": 1761600000.5, "frame_id": "", "meta": {}}, "path": "pick_cell.arm.jtc", "tick": 1250,
           "level": 30, "message": "tracking error 0.02 rad"}
    record = LogRecord.from_dict(old)
    assert record.code == "" and record.message == "tracking error 0.02 rad"
    assert LogRecord.from_dict(record.to_dict()) == record
    assert {key: value for key, value in record.to_dict().items() if key != "_type"}["header"]["meta"] == {}


def test_meta_keys_are_namespaced():
    assert event_meta("procedure.fail", {"step": "w2_seek"}) == {
        EVENT_CODE_KEY: "procedure.fail", EVENT_ARG_PREFIX + "step": "w2_seek"}


@pytest.mark.parametrize("code", ["", "Rezero", "jtc collision", "jtc.", ".jtc", "jtc..x", 3])
def test_a_bad_code_is_refused(code):
    with pytest.raises(ValueError):
        LogRecord.event(code, path="x")


def test_an_unspellable_arg_is_refused():
    with pytest.raises(TypeError):
        LogRecord.event("rezero", path="x", joints=[1, 2])
    with pytest.raises(ValueError):
        LogRecord.event("rezero", path="x", deg=float("nan"))


def test_numpy_scalars_are_spelled_like_python_numbers():
    np = pytest.importorskip("numpy")
    record = LogRecord.event("rezero", path="x", joint=np.int64(14), deg=np.float64(-169.85))
    assert record.args == {"joint": "14", "deg": "-169.85"}
