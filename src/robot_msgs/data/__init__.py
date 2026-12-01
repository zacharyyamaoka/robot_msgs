"""data — what to record, keep and offload, as intent with no backend behind it.

WHY a domain of its own (Zach, Daily Note 2026-11-30): "I want to have implementation independent
classes/domains types etc, so we can describe the intent". Every recorder and store surveyed
shares the same nouns, so they are written once here and backends (MCAP files, Rerun, ReductStore,
rosbag2 snapshots, the Isaac ROS data recorder, Roboto) implement them:

- `Channel` a stream to record; `Fidelity` how densely; `Retention` a store's limits and
  `WHEN_FULL` behaviour; together the always-on ring.
- `Trigger` a condition that saves a `Window` of full fidelity around each `Event` it raises,
  within a daily budget.
- `RecordingRef` where a kept span lives: a reference, never the bytes inline.
- `Replication` copies matching data between stores (edge → office) under a bandwidth cap.
- `RecordingPolicy` is all of it in one value, so changing what a site records ships and rolls
  out like any other artifact.
- `select_windows(events, policy)` runs the intent: the merged, budgeted windows to keep.

Design and prior art: vault note "The Outside View — Data Flow, the Company Black Box and the Top
Level (2026-11-30)" §2.3–2.4.
"""

from robot_msgs.data import predicate
from robot_msgs.data.availability import AVAILABILITY, Availability
from robot_msgs.data.channel import Channel
from robot_msgs.data.clip import Clip
from robot_msgs.data.event import Event
from robot_msgs.data.fidelity import Fidelity
from robot_msgs.data.query import FIDELITIES, INCLUDE, Query
from robot_msgs.data.recording_policy import RecordingPolicy
from robot_msgs.data.recording_ref import RecordingRef
from robot_msgs.data.replication import Replication
from robot_msgs.data.region import Region
from robot_msgs.data.retention import FIFO, REFUSE, WHEN_FULL, Retention
from robot_msgs.data.select import select_windows
from robot_msgs.data.time_range import TimeRange
from robot_msgs.data.trigger import Trigger
from robot_msgs.data.window import Window

__all__ = [
    "AVAILABILITY",
    "FIDELITIES",
    "FIFO",
    "INCLUDE",
    "REFUSE",
    "WHEN_FULL",
    "Availability",
    "Channel",
    "Clip",
    "Event",
    "Fidelity",
    "Query",
    "RecordingPolicy",
    "RecordingRef",
    "Region",
    "Replication",
    "Retention",
    "TimeRange",
    "Trigger",
    "Window",
    "predicate",
    "select_windows",
]
