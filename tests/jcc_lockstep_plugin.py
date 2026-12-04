"""pytest plugin (`-p jcc_lockstep_plugin`, with tests/ on PYTHONPATH): every JointCommandController the robot_msgs tests
build becomes a jcc_lockstep.Lockstep, so each existing test also holds the C++ twin to the Python law after every call.
At the end it writes the call counts to $JCC_LOCKSTEP_COUNTS (JSON), so the caller can see the lockstep really ran.

WHY patch the names and not the class: controller_manager keeps the original for isinstance (Lockstep is a subclass) and
the reference module keeps its own class, so the Python side stays the untouched law."""

import json
import os

import robot_msgs.control as control
import robot_msgs.control.run as run

from jcc_lockstep import COUNTS, Lockstep


def pytest_configure(config):
    control.JointCommandController = Lockstep
    run.JointCommandController = Lockstep


def pytest_unconfigure(config):
    path = os.environ.get("JCC_LOCKSTEP_COUNTS")
    if path:
        with open(path, "w") as handle:
            json.dump(COUNTS, handle)
