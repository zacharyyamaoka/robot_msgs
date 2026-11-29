"""robot_msgs.interaction: the user as a sensor — requests in, responses out, by the sender's id.

Written from the brief (Zach, Daily Note 2026-11-29): one request stream of typed kinds, every
request keeps its raw text, the robot only echoes the sender's id, responses walk a fixed status
lifecycle, SI on the wire.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

import robot_msgs
from robot_msgs.interaction import (
    RESPONSE_STATUSES,
    CommandRequest,
    TeleopRequest,
    TextRequest,
    UserRequest,
    UserResponse,
)
from robot_msgs.std import Header

COMMON = dict(header=Header(stamp=1.25), request_id="zach-1", source="zach")


def test_every_kind_is_a_user_request_with_raw_text():
    kinds = (
        TextRequest(**COMMON, text="please go home"),
        CommandRequest(**COMMON, text="/home", verb="home"),
        TeleopRequest(**COMMON, text="/jog 40", name=("pendulum",), velocity=[math.radians(40)]),
    )
    for request in kinds:
        assert isinstance(request, UserRequest)
        assert request.text and request.request_id == "zach-1" and request.source == "zach"
        assert request.header.stamp == 1.25


def test_text_is_required_on_every_request():
    with pytest.raises(TypeError):
        CommandRequest(**COMMON, verb="home")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        TextRequest(**COMMON)  # type: ignore[call-arg]


@pytest.mark.parametrize("field", ["request_id", "source"])
def test_request_id_and_source_must_be_named(field):
    with pytest.raises(ValueError, match=field):
        TextRequest(**{**COMMON, field: " "}, text="hi")


def test_header_must_be_a_header():
    with pytest.raises(TypeError, match="header"):
        TextRequest(header=1.25, request_id="a", source="b", text="hi")  # type: ignore[arg-type]


def test_command_args_are_floats_and_finite():
    command = CommandRequest(**COMMON, text="/jog 0.5", verb="jog", args=(1,))
    assert command.args == (1.0,) and type(command.args[0]) is float
    with pytest.raises(ValueError, match="finite"):
        CommandRequest(**COMMON, text="/jog", verb="jog", args=(math.nan,))
    with pytest.raises(TypeError):
        CommandRequest(**COMMON, text="/jog", verb="jog", args="12")
    with pytest.raises(ValueError, match="verb"):
        CommandRequest(**COMMON, text="/", verb="")


def test_teleop_velocity_is_one_si_number_per_joint():
    teleop = TeleopRequest(**COMMON, text="stick", name=("j1", "j2"), velocity=[0.1, -0.2])
    assert teleop.velocity.dtype == np.float64 and not teleop.velocity.flags.writeable
    assert teleop.velocity_of("j2") == -0.2
    with pytest.raises(KeyError, match="j3"):
        teleop.velocity_of("j3")
    with pytest.raises(ValueError, match="one number per name"):
        TeleopRequest(**COMMON, text="stick", name=("j1",), velocity=[0.1, 0.2])
    with pytest.raises(ValueError, match="duplicate"):
        TeleopRequest(**COMMON, text="stick", name=("j1", "j1"), velocity=[0.1, 0.2])
    with pytest.raises(TypeError, match="tuple of joint names"):
        TeleopRequest(**COMMON, text="stick", name="j1", velocity=[0.1])
    with pytest.raises(ValueError, match="finite"):
        TeleopRequest(**COMMON, text="stick", name=("j1",), velocity=[math.inf])


def test_response_status_is_one_of_the_lifecycle():
    assert RESPONSE_STATUSES == ("received", "accepted", "refused", "running", "done", "answer")
    for status in RESPONSE_STATUSES:
        assert UserResponse(header=Header(), request_id="zach-1", status=status).status == status
    with pytest.raises(ValueError, match="status"):
        UserResponse(header=Header(), request_id="zach-1", status="ok")
    with pytest.raises(ValueError, match="request_id"):
        UserResponse(header=Header(), request_id="", status="done")


def test_messages_are_frozen():
    request = TextRequest(**COMMON, text="hi")
    response = UserResponse(header=Header(), request_id="zach-1", status="received", text="hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.text = "bye"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        response.status = "done"  # type: ignore[misc]


def test_a_mixed_request_stream_round_trips_through_json_as_its_own_kinds(tmp_path):
    stream = [
        TextRequest(**COMMON, text="please go home"),
        CommandRequest(**{**COMMON, "request_id": "zach-2"}, text="/home", verb="home"),
        TeleopRequest(**{**COMMON, "request_id": "zach-3"}, text="/jog 40", name=("pendulum",),
                      velocity=[math.radians(40)]),
        UserResponse(header=Header(stamp=1.27), request_id="zach-1", status="accepted",
                     text="home"),
    ]  # fmt: skip
    decoded = [robot_msgs.from_dict(json.loads(json.dumps(msg.to_dict()))) for msg in stream]
    assert decoded == stream and [type(msg) for msg in decoded] == [type(msg) for msg in stream]
    assert stream[0].to_dict()["_type"] == "interaction/TextRequest"
    robot_msgs.save(stream, tmp_path / "stream.json")
    assert robot_msgs.load(tmp_path / "stream.json") == stream
