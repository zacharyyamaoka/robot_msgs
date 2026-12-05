"""WaypointType — what a waypoint MEANS in a motion: its semantic phase, chosen from a fixed set."""

from __future__ import annotations

import enum


class WaypointType(enum.StrEnum):
    """The phase a waypoint marks, for the tools that key on it (a cycle ends at `READY`, a moving target is caught at
    `CLOSE`). A `StrEnum`: it is its own JSON value, and ``WaypointType("close")`` reads one back.

    WHY an enum beside a free `label` (Zach, 2026-12-05): "the label is the human-readable thing, the type is the
    semantic meaning, and we should probably have an enum for the type so you choose from a predefined set." The
    members are `robot_msgs.manipulation.LABELS`, word for word (the flat `manipulation.Waypoint` keeps its `name` /
    `label` and converts to `label` / `type`).

    | member | the tool is | bam_traj_gen's pick-and-place name |
    |---|---|---|
    | `START` | where the plan starts (the current pose) | `start` |
    | `HOME` | at the robot's rest pose | — |
    | `APPROACH` | high above the pick | `above_pick` |
    | `PRE_GRASP` | just above the grasp, jaws open | `pre_grasp` |
    | `GRASP` | at the grasp pose, jaws still open | `start_grasp` |
    | `CLOSE` | at the grasp, jaws closed on the object | `closed_grasp` |
    | `LIFT` | lifting the object clear | `lift` |
    | `CARRY` | high above the place, object held | `above_place` |
    | `PRE_PLACE` | just above the place | `pre_place` |
    | `PLACE` | at the place pose, object still held | `start_place` |
    | `RELEASE` | at the place, jaws open | `open_grasp` |
    | `RETREAT` | backing off the placed object | `retreat` |
    | `READY` | clear of the cell: the arm can take its next job | — |
    """

    START = "start"
    HOME = "home"
    APPROACH = "approach"
    PRE_GRASP = "pre_grasp"
    GRASP = "grasp"
    CLOSE = "close"
    LIFT = "lift"
    CARRY = "carry"
    PRE_PLACE = "pre_place"
    PLACE = "place"
    RELEASE = "release"
    RETREAT = "retreat"
    READY = "ready"


WAYPOINT_TYPES: tuple[str, ...] = tuple(member.value for member in WaypointType)
