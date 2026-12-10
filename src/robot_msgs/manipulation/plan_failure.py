"""PlanFailure — why a motion planner refused; PlanResult — its verdict, with the IK's behind it.

The members follow moveit_msgs' MoveItErrorCodes where MoveIt has the failure (same names, the
code in ``.moveit``), and add OMPL's (INFEASIBLE, APPROXIMATE_SOLUTION) and cuRobo's
(TRAJECTORY_INFEASIBLE: its DT_EXCEPTION / TRAJOPT_FAIL) where it does not.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

from robot_msgs._core import Msg, set_field
from robot_msgs.geometry.vector3 import expect_type
from robot_msgs.manipulation.ik_failure import IKCheckResult, _float_or_nan
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


class PlanFailure(enum.StrEnum):
    """The standard reasons a motion planner refuses. A `StrEnum`: it is its own JSON value.

    | member | MoveItErrorCodes | others |
    |---|---|---|
    | `PLANNING_FAILED` | PLANNING_FAILED -1 | OMPL TIMEOUT (no solution found), cuRobo GRAPH_FAIL |
    | `INFEASIBLE` | - | OMPL INFEASIBLE: the planner proved there is none |
    | `APPROXIMATE_SOLUTION` | - | OMPL APPROXIMATE_SOLUTION: only near the goal |
    | `INVALID_MOTION_PLAN` | INVALID_MOTION_PLAN -2 | a path sample collides or breaks a limit |
    | `MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE` | -3 | |
    | `TRAJECTORY_INFEASIBLE` | - | cuRobo DT_EXCEPTION / TRAJOPT_FAIL: no timing within the speed, acceleration or torque limits |
    | `TIMED_OUT` | TIMED_OUT -6 | OMPL TIMEOUT |
    | `PREEMPTED` | PREEMPTED -7 | |
    | `START_STATE_IN_COLLISION` | -10 | cuRobo INVALID_START_STATE_WORLD/SELF_COLLISION |
    | `START_STATE_VIOLATES_PATH_CONSTRAINTS` | -11 | |
    | `START_STATE_INVALID` | -26 | OMPL INVALID_START, cuRobo INVALID_START_STATE_JOINT_LIMITS |
    | `GOAL_IN_COLLISION` | -12 | |
    | `GOAL_VIOLATES_PATH_CONSTRAINTS` | -13 | |
    | `GOAL_CONSTRAINTS_VIOLATED` | -14 | |
    | `GOAL_STATE_INVALID` | -27 | OMPL INVALID_GOAL |
    | `NO_IK_SOLUTION` | NO_IK_SOLUTION -31 | cuRobo IK_FAIL; the IK's own `IKCheckResult`s say which check |
    | `INVALID_REQUEST` | INVALID_GROUP_NAME -15 ... INVALID_OBJECT_NAME -19, UNRECOGNIZED_GOAL_TYPE -28 | OMPL UNRECOGNIZED_GOAL_TYPE, cuRobo INVALID_QUERY |
    | `STALE_INPUT` | ROBOT_STATE_STALE -23, SENSOR_INFO_STALE -24 | a scene or measurement too old to plan on |
    | `CRASH` | CRASH -29 | OMPL CRASH |
    | `ABORT` | ABORT -30 | OMPL ABORT |
    | `FAILURE` | FAILURE 99999 | unclassified |

    WHY (Zach, 2026-12-01): "just like we have those standard failures, we want the planner to
    also have an enum that allows it to tell us its standard failures ... That should be a robot
    message type."
    """

    PLANNING_FAILED = "planning_failed"
    INFEASIBLE = "infeasible"
    APPROXIMATE_SOLUTION = "approximate_solution"
    INVALID_MOTION_PLAN = "invalid_motion_plan"
    MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE = "motion_plan_invalidated_by_environment_change"
    TRAJECTORY_INFEASIBLE = "trajectory_infeasible"
    TIMED_OUT = "timed_out"
    PREEMPTED = "preempted"
    START_STATE_IN_COLLISION = "start_state_in_collision"
    START_STATE_VIOLATES_PATH_CONSTRAINTS = "start_state_violates_path_constraints"
    START_STATE_INVALID = "start_state_invalid"
    GOAL_IN_COLLISION = "goal_in_collision"
    GOAL_VIOLATES_PATH_CONSTRAINTS = "goal_violates_path_constraints"
    GOAL_CONSTRAINTS_VIOLATED = "goal_constraints_violated"
    GOAL_STATE_INVALID = "goal_state_invalid"
    NO_IK_SOLUTION = "no_ik_solution"
    INVALID_REQUEST = "invalid_request"
    STALE_INPUT = "stale_input"
    CRASH = "crash"
    ABORT = "abort"
    FAILURE = "failure"

    @property
    def doc(self) -> str:
        """What the refusal means, in plain words (a viewer's tooltip)."""
        return _PLAN_DOC[self][1]

    @property
    def stage(self) -> str:
        """``start`` | ``goal`` | ``ik`` | ``path`` | ``timing`` | ``search`` | ``request`` | ``run``."""
        return _PLAN_DOC[self][0]

    @property
    def moveit(self) -> tuple[str, int]:
        """The MoveItErrorCodes name and value a ROS bridge reports it as."""
        return _PLAN_MOVEIT[self]


_PLAN_DOC: dict[PlanFailure, tuple[str, str]] = {
    PlanFailure.PLANNING_FAILED: (
        "search",
        "The planner found no motion (and did not prove none exists).",
    ),
    PlanFailure.INFEASIBLE: ("search", "The planner proved no motion exists."),
    PlanFailure.APPROXIMATE_SOLUTION: ("search", "Only a motion ending near the goal was found."),
    PlanFailure.INVALID_MOTION_PLAN: (
        "path",
        "A sample of the path, or a step between samples, collides or breaks a limit.",
    ),
    PlanFailure.MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE: (
        "path",
        "The scene changed under a planned motion and it no longer clears.",
    ),
    PlanFailure.TRAJECTORY_INFEASIBLE: (
        "timing",
        "The path has no timing inside the speed, acceleration, jerk or torque limits.",
    ),
    PlanFailure.TIMED_OUT: ("run", "The planner ran past its wall-clock budget."),
    PlanFailure.PREEMPTED: ("run", "A newer request replaced this one."),
    PlanFailure.START_STATE_IN_COLLISION: ("start", "The start state collides."),
    PlanFailure.START_STATE_VIOLATES_PATH_CONSTRAINTS: (
        "start",
        "The start state breaks a path constraint.",
    ),
    PlanFailure.START_STATE_INVALID: (
        "start",
        "The start state is outside the joint limits or invalid.",
    ),
    PlanFailure.GOAL_IN_COLLISION: (
        "goal",
        "Every goal state collides with the robot itself or the scene (a floor, a keep-out).",
    ),
    PlanFailure.GOAL_VIOLATES_PATH_CONSTRAINTS: ("goal", "The goal breaks a path constraint."),
    PlanFailure.GOAL_CONSTRAINTS_VIOLATED: ("goal", "No goal state meets the goal constraints."),
    PlanFailure.GOAL_STATE_INVALID: (
        "goal",
        "The goal state is outside the joint limits or invalid.",
    ),
    PlanFailure.NO_IK_SOLUTION: (
        "ik",
        "No IK solution passes the kinematic checks (the result's `ik` says which).",
    ),
    PlanFailure.INVALID_REQUEST: (
        "request",
        "The request is malformed (unknown group, link or object, a goal type the planner does "
        "not take).",
    ),
    PlanFailure.STALE_INPUT: ("request", "The robot state or a measurement is too old to plan on."),
    PlanFailure.CRASH: ("run", "The planner crashed."),
    PlanFailure.ABORT: ("run", "The planner aborted for another reason."),
    PlanFailure.FAILURE: ("run", "Unclassified failure."),
}

_PLAN_MOVEIT: dict[PlanFailure, tuple[str, int]] = {
    PlanFailure.PLANNING_FAILED: ("PLANNING_FAILED", -1),
    PlanFailure.INFEASIBLE: ("PLANNING_FAILED", -1),
    PlanFailure.APPROXIMATE_SOLUTION: ("PLANNING_FAILED", -1),
    PlanFailure.INVALID_MOTION_PLAN: ("INVALID_MOTION_PLAN", -2),
    PlanFailure.MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE: (
        "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE",
        -3,
    ),
    PlanFailure.TRAJECTORY_INFEASIBLE: ("INVALID_MOTION_PLAN", -2),
    PlanFailure.TIMED_OUT: ("TIMED_OUT", -6),
    PlanFailure.PREEMPTED: ("PREEMPTED", -7),
    PlanFailure.START_STATE_IN_COLLISION: ("START_STATE_IN_COLLISION", -10),
    PlanFailure.START_STATE_VIOLATES_PATH_CONSTRAINTS: (
        "START_STATE_VIOLATES_PATH_CONSTRAINTS",
        -11,
    ),
    PlanFailure.START_STATE_INVALID: ("START_STATE_INVALID", -26),
    PlanFailure.GOAL_IN_COLLISION: ("GOAL_IN_COLLISION", -12),
    PlanFailure.GOAL_VIOLATES_PATH_CONSTRAINTS: ("GOAL_VIOLATES_PATH_CONSTRAINTS", -13),
    PlanFailure.GOAL_CONSTRAINTS_VIOLATED: ("GOAL_CONSTRAINTS_VIOLATED", -14),
    PlanFailure.GOAL_STATE_INVALID: ("GOAL_STATE_INVALID", -27),
    PlanFailure.NO_IK_SOLUTION: ("NO_IK_SOLUTION", -31),
    PlanFailure.INVALID_REQUEST: ("INVALID_GROUP_NAME", -15),
    PlanFailure.STALE_INPUT: ("ROBOT_STATE_STALE", -23),
    PlanFailure.CRASH: ("CRASH", -29),
    PlanFailure.ABORT: ("ABORT", -30),
    PlanFailure.FAILURE: ("FAILURE", 99999),
}

PLAN_FAILURES: tuple[str, ...] = tuple(member.value for member in PlanFailure)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class PlanResult(Msg):
    """A motion planner's verdict on one request.

    - `failure`: why it refused (`PlanFailure`), ``None`` when it planned (`ok`).
    - `message`: why, in words.
    - `ik`: the IK checks behind it (a NO_IK_SOLUTION's, or the goal's): `IKCheckResult`s.
    - `joints` / `links`: the offending joints and links; `margin` in `unit` (negative past the
      limit, NaN where there is no scalar distance).
    - `stage`: where in the plan it stopped (a leg's or a waypoint's name; free text).
    - `planning_time`: wall-clock seconds spent (NaN unknown). `header.stamp`: when.
    """

    failure: PlanFailure | None = None
    message: str = ""
    ik: tuple[IKCheckResult, ...] = ()
    joints: tuple[str, ...] = ()
    links: tuple[str, ...] = ()
    margin: float = math.nan
    unit: str = ""
    stage: str = ""
    planning_time: float = math.nan
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        expect_type("PlanResult.header", self.header, Header)
        if self.failure is not None:
            try:
                set_field(self, "failure", PlanFailure(self.failure))
            except ValueError:
                raise ValueError(
                    f"PlanResult.failure must be None or one of {PLAN_FAILURES}, "
                    f"got {self.failure!r}"
                ) from None
        ik = tuple(self.ik)
        for index, check in enumerate(ik):
            expect_type(f"PlanResult.ik[{index}]", check, IKCheckResult)
        set_field(self, "ik", ik)
        set_field(self, "message", str(self.message))
        set_field(self, "joints", tuple(str(name) for name in self.joints))
        set_field(self, "links", tuple(str(name) for name in self.links))
        set_field(self, "margin", _float_or_nan("PlanResult", "margin", self.margin))
        set_field(self, "unit", str(self.unit))
        set_field(self, "stage", str(self.stage))
        time = float(self.planning_time)
        if not (math.isnan(time) or (math.isfinite(time) and time >= 0.0)):
            raise ValueError(f"PlanResult.planning_time must be >= 0 or NaN, got {time!r}")
        set_field(self, "planning_time", time)

    @property
    def ok(self) -> bool:
        return self.failure is None

    @property
    def moveit(self) -> tuple[str, int]:
        """The MoveItErrorCodes name and value (``("SUCCESS", 1)`` when it planned)."""
        return ("SUCCESS", 1) if self.failure is None else self.failure.moveit

    @property
    def failed_ik(self) -> tuple[IKCheckResult, ...]:
        """The IK checks that failed."""
        return tuple(check for check in self.ik if check.ok is False)
