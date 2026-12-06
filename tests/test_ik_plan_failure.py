"""IKFailure / IKCheckResult and PlanFailure / PlanResult (0.16): the standard IK and planner failures."""

import json
import math

import pytest

from robot_msgs.manipulation import (
    IK_FAILURES,
    PLAN_FAILURES,
    IKCheckResult,
    IKFailure,
    PlanFailure,
    PlanResult,
)

# moveit_msgs/msg/MoveItErrorCodes.msg (master): the codes PlanFailure reuses by name
MOVEIT = {
    "SUCCESS": 1,
    "FAILURE": 99999,
    "PLANNING_FAILED": -1,
    "INVALID_MOTION_PLAN": -2,
    "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE": -3,
    "TIMED_OUT": -6,
    "PREEMPTED": -7,
    "START_STATE_IN_COLLISION": -10,
    "START_STATE_VIOLATES_PATH_CONSTRAINTS": -11,
    "GOAL_IN_COLLISION": -12,
    "GOAL_VIOLATES_PATH_CONSTRAINTS": -13,
    "GOAL_CONSTRAINTS_VIOLATED": -14,
    "INVALID_GROUP_NAME": -15,
    "INVALID_ROBOT_STATE": -17,
    "ROBOT_STATE_STALE": -23,
    "START_STATE_INVALID": -26,
    "GOAL_STATE_INVALID": -27,
    "CRASH": -29,
    "ABORT": -30,
    "NO_IK_SOLUTION": -31,
}


def test_every_member_is_documented_and_maps_to_a_real_moveit_code():
    for member in IKFailure:
        assert (
            member.title
            and member.doc
            and member.kind
            in ("geometry", "limits", "collision", "constraint", "solver", "request")
        )
        name, code = member.moveit
        assert MOVEIT[name] == code
    for member in PlanFailure:
        assert member.doc and member.stage
        name, code = member.moveit
        assert MOVEIT[name] == code
    # MoveIt-aligned: wherever MoveIt names the failure, the member IS that name
    for member in PlanFailure:
        if member.name in MOVEIT:
            assert member.moveit == (member.name, MOVEIT[member.name])


def test_the_failures_zach_asked_for_are_there():
    for name in (
        "unreachable",
        "linkage_non_closure",
        "near_singularity",
        "joint_limits",
        "self_collision",
        "scene_collision",
        "no_convergence",
        "timed_out",
        "invalid_input",
    ):
        assert name in IK_FAILURES
    for name in (
        "no_ik_solution",
        "start_state_in_collision",
        "goal_in_collision",
        "timed_out",
        "invalid_motion_plan",
        "infeasible",
        "trajectory_infeasible",
    ):
        assert name in PLAN_FAILURES


def test_str_enum_is_its_own_json_value():
    assert IKFailure.NEAR_SINGULARITY == "near_singularity"
    assert str(PlanFailure.GOAL_IN_COLLISION) == "goal_in_collision"
    assert json.dumps(IKFailure.JOINT_LIMITS) == '"joint_limits"'


def test_ik_check_result_coerces_validates_and_round_trips():
    result = IKCheckResult(
        failure="near_singularity",
        ok=False,
        margin=-0.01,
        threshold=0.05,
        unit="fraction",
        joints=["J2", "C1"],
        message="fold margin 0.04",
    )
    assert result.failure is IKFailure.NEAR_SINGULARITY and result.failed and result.judged
    assert result.joints == ("J2", "C1")
    data = json.loads(json.dumps(result.to_dict()))
    assert data["failure"] == "near_singularity"
    assert IKCheckResult.from_dict(data) == result
    unjudged = IKCheckResult(failure=IKFailure.SELF_COLLISION, ok=None, message="no pose")
    assert not unjudged.judged and not unjudged.failed and math.isnan(unjudged.margin)
    with pytest.raises(ValueError, match="failure must be one of"):
        IKCheckResult(failure="singular", ok=False)
    with pytest.raises(ValueError, match="ok must be"):
        IKCheckResult(failure=IKFailure.JOINT_LIMITS, ok=1)
    with pytest.raises(ValueError, match="pairs"):
        IKCheckResult(failure=IKFailure.SELF_COLLISION, ok=False, pairs=(("a", "b", "c"),))
    with pytest.raises(ValueError, match="margin"):
        IKCheckResult(failure=IKFailure.JOINT_LIMITS, ok=False, margin=math.inf)


def test_plan_result_success_and_failure():
    planned = PlanResult(planning_time=1.5)
    assert planned.ok and planned.moveit == ("SUCCESS", 1)
    refused = PlanResult(
        failure="no_ik_solution",
        message="no yaw admits the grasp",
        ik=[
            IKCheckResult(failure=IKFailure.UNREACHABLE, ok=True),
            IKCheckResult(failure=IKFailure.JOINT_LIMITS, ok=False, joints=("W2",)),
        ],
    )
    assert refused.failure is PlanFailure.NO_IK_SOLUTION and not refused.ok
    assert refused.moveit == ("NO_IK_SOLUTION", -31)
    assert [c.failure for c in refused.failed_ik] == [IKFailure.JOINT_LIMITS]
    assert PlanResult.from_dict(json.loads(json.dumps(refused.to_dict()))) == refused
    with pytest.raises(ValueError, match="failure must be None or one of"):
        PlanResult(failure="nope")
    with pytest.raises(ValueError, match="planning_time"):
        PlanResult(planning_time=-1.0)
    with pytest.raises(TypeError):
        PlanResult(ik=("joint_limits",))


def test_reach_analysis_failures_are_standard_members():
    """robot_reach re-checks every IK claim and reports why a branch fails; each reason is a member here
    (0.23), so its int8 storage codes alias these names 1:1 instead of hand-rolling a second vocabulary."""
    assert IKFailure.COLLISION.kind == "collision"  # a collision whose side (self / scene) is not known
    assert IKFailure.TORQUE_LIMITS.kind == "limits"  # static holding torque over a joint's limit
    assert IKFailure.FK_MISMATCH.kind == "solver"  # FK of the solver's answer misses the target
    assert IKFailure.COLLISION.moveit == ("GOAL_IN_COLLISION", -12)
    for name in ("collision", "torque_limits", "fk_mismatch"):
        assert name in IK_FAILURES
