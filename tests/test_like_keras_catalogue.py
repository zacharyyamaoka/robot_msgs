"""robot_msgs announces itself to like_keras as a message catalogue, by entry point, importing nothing above it."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np

import robot_msgs
from robot_msgs._like_keras import catalogue
from robot_msgs.control import ServoState
from robot_msgs.sensor import Image
from robot_msgs.std import Header

REPO = Path(__file__).resolve().parents[1]


def test_entry_point_names_the_spec_function() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert project["entry-points"]["like_keras.catalogues"] == {
        "robot_msgs": "robot_msgs._like_keras:catalogue"
    }


def test_spec_is_the_registry_and_the_round_trips() -> None:
    spec = catalogue()
    assert spec["name"] == "robot_msgs" and spec["version"] == robot_msgs.__version__
    types = spec["types"]()
    assert types["control/ServoState"] is ServoState and types["std/Header"] is Header
    assert all(issubclass(cls, spec["base"]) for cls in types.values())
    state = ServoState(name=("j1",), position=[0.5], fault=[3])
    assert spec["from_dict"](spec["to_dict"](state)) == state
    received = np.frombuffer(np.arange(3.0).tobytes(), "<f8")
    assert spec["adopt"](received) is received
    assert ("control/ServoState", "fault") in {tuple(pair) for pair in spec["int64_arrays"]}
    assert state.fault.dtype == np.int64  # what the table records


def test_image_data_is_a_shaped_array() -> None:
    """Image.data keeps the dtype and shape its encoding names, which the plain-array annotation does not say: the
    table tells like_keras to carry both (its CONTRACT §15 A76)."""
    spec = catalogue()
    assert ("sensor/Image", "data") in {tuple(pair) for pair in spec["shaped_arrays"]}
    assert Image(data=np.zeros((2, 3, 3), np.uint8), encoding="rgb8").data.dtype == np.uint8


def test_the_spec_module_imports_no_like_keras() -> None:
    code = (
        "import sys, robot_msgs._like_keras as m; m.catalogue(); "
        "assert 'like_keras' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
