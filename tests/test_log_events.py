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


@pytest.mark.parametrize("code", ["a.b\n", "a.1b", "a.b\n\n", "a.", "jtc.9x"])
def test_a_trailing_newline_or_digit_led_segment_is_refused(code):
    with pytest.raises(ValueError):
        LogRecord.event(code, path="x")


def test_reusing_a_header_does_not_leak_its_old_event_args():
    first = LogRecord.event("rezero", path="x", header=STAMP, joint=14, deg=1.5)
    second = LogRecord.event("jtc.collision", path="x", header=first.header, joint="W2")
    assert second.code == "jtc.collision" and second.args == {"joint": "W2"}
    assert second.header.meta["origin"] == "rig"


@pytest.mark.parametrize("name", ["", "a.b", "1x", "has space", "a-b"])
def test_a_bad_arg_name_is_refused(name):
    with pytest.raises(ValueError, match="arg name"):
        event_meta("rezero", {name: 1})


@pytest.mark.parametrize("name", ["code", "message", "path", "tick", "level", "header"])
def test_a_reserved_arg_name_goes_through_event_meta_not_kwargs(name):
    # as a keyword it is LogRecord.event's own parameter (see the docstring), so the arg is passed via event_meta
    meta = event_meta("rezero", {name: 1})
    record = LogRecord(header=STAMP.replace(meta=meta), path="x", tick=0, level=logging.INFO, message="rezero")
    assert record.code == "rezero" and record.args == {name: "1"}


def test_an_event_that_would_overflow_the_32_entry_meta_map_is_refused():
    args = {f"a{i}": i for i in range(31)}
    LogRecord.event("rezero", path="x", header=Header(stamp=1.0), **args)  # 1 code + 31 args = 32: fits
    with pytest.raises(ValueError, match="32"):
        LogRecord.event("rezero", path="x", header=Header(stamp=1.0), **args, a31=1)
    crowded = Header(stamp=1.0, meta={f"k{i}": "v" for i in range(10)})
    with pytest.raises(ValueError, match="32"):
        LogRecord.event("rezero", path="x", header=crowded, **{f"a{i}": 1 for i in range(23)})
