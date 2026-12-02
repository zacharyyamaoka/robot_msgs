"""manipulation — what a grasp detector hands the trajectory generator, and what it takes in.

A grasp detector emits a `GraspPose` (a tool pose plus jaw widths). A pick recipe, or a detector
that wants its own approach, emits a `WaypointAction`: named `Waypoint`s the tool frame passes
through, all in one frame, with what the gripper and path do at each. The generator turns that
into a `JointTrajectory`. moveit_msgs is the ROS analogue (`Grasp`, `MotionPlanRequest`).

A robot's saved positions are `NamedPose`s ("ready", "home"): MoveIt's SRDF `<group_state>`, looked
up by name (`find_named_pose`) so no consumer copies the numbers.

Whether the hand is holding it is a `GraspStatus`: the belief a grasp monitor publishes every
control tick (confidence = P(holding the expected item), held, state, the jaw's gap as a fraction
of its span, a reason, the previous state for edges); `GraspExpectation` is its prior, the band
of jaw openings the expected item may hold the claw at.

Why an IK solution or a plan fails is a standard name: `IKFailure` (unreachable, linkage non-closure,
near singularity, joint limits, self / scene collision, ...) on each `IKCheckResult`, and
`PlanFailure` (MoveItErrorCodes' names plus OMPL's and cuRobo's) on a planner's `PlanResult`.

Which body pairs a collision checker may skip is an `AllowedCollisionMatrix` (moveit_msgs'
message plus the SRDF `<disable_collisions>` reason per pair). Everything a planner must not hit is a
`CollisionScene` of `CollisionElement`s (moveit_msgs' PlanningScene / CollisionObject, each element
tagged scene | object | self, fixed | moving, rigid | deformable, with a margin and a contact policy).
"""

from robot_msgs.manipulation.allowed_collision_matrix import (
    REASONS,
    AllowedCollisionMatrix,
    allowed_collision_matrix_from_srdf,
    allowed_collision_matrix_to_srdf,
)
from robot_msgs.manipulation.cartesian_limits import CartesianLimits
from robot_msgs.manipulation.collision_scene import (
    COMPLIANCES,
    CONTACT_POLICIES,
    MOTIONS,
    SOURCES,
    CollisionElement,
    CollisionScene,
)
from robot_msgs.manipulation.grasp_pose import GraspPose
from robot_msgs.manipulation.grasp_status import (
    GRASP_FAILURES,
    GRASP_STATES,
    GraspExpectation,
    GraspStatus,
)
from robot_msgs.manipulation.ik_failure import IK_FAILURES, IKCheckResult, IKFailure
from robot_msgs.manipulation.ik_ranking import IKBranchRanking
from robot_msgs.manipulation.named_pose import (
    NAMED_POSES_SCHEMA,
    InverseKinematics,
    NamedPose,
    check_named_poses,
    find_named_pose,
    named_poses_from_json,
    named_poses_from_srdf,
    named_poses_to_json,
    named_poses_to_srdf,
    nearest_solution,
)
from robot_msgs.manipulation.plan_failure import PLAN_FAILURES, PlanFailure, PlanResult
from robot_msgs.manipulation.waypoint import LABELS, Waypoint, WaypointLabel

# isort: split
from robot_msgs.manipulation.waypoint_action import WaypointAction

__all__ = [
    "COMPLIANCES",
    "CONTACT_POLICIES",
    "GRASP_FAILURES",
    "GRASP_STATES",
    "IK_FAILURES",
    "LABELS",
    "MOTIONS",
    "NAMED_POSES_SCHEMA",
    "PLAN_FAILURES",
    "REASONS",
    "SOURCES",
    "AllowedCollisionMatrix",
    "CartesianLimits",
    "CollisionElement",
    "CollisionScene",
    "GraspExpectation",
    "GraspPose",
    "GraspStatus",
    "IKBranchRanking",
    "IKCheckResult",
    "IKFailure",
    "InverseKinematics",
    "NamedPose",
    "PlanFailure",
    "PlanResult",
    "Waypoint",
    "WaypointAction",
    "WaypointLabel",
    "allowed_collision_matrix_from_srdf",
    "allowed_collision_matrix_to_srdf",
    "check_named_poses",
    "find_named_pose",
    "named_poses_from_json",
    "named_poses_from_srdf",
    "named_poses_to_json",
    "named_poses_to_srdf",
    "nearest_solution",
]
