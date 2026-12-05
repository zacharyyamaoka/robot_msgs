"""trajectory — samples at strictly increasing times; one entity, many views.

Beside `JointTrajectory` and `PoseTrajectory`, every stream a robot records is one: what servos
report (`ServoStateTrajectory`) and are sent (`ServoCommandTrajectory`), an IMU (`ImuTrajectory`),
an F/T sensor (`WrenchTrajectory`) and a camera (`ImageTrajectory`). A JointState log is a
`JointTrajectory.from_joint_states(states)`. A plan with triggers and decision-point branches on
top of a plain JointTrajectory is a `ConditionalJointTrajectory` (it flattens back to a plain one); one with per-joint stiffness, damping and max_effort on
top is a `CompliantJointTrajectory` (`nominal()` reduces it to a plain one).

Before any timing: a `Path` is poses in order (nav_msgs/Path), and a `WaypointTrajectory` is the
request a generator turns into a JointTrajectory: `Waypoint`s (a pose plus nested `WaypointParams`:
`PointParams`, `ArmParams`, `HandParams`, `PathParams`) and the `WaypointTrajectoryParams` that hold for all.
"""

from robot_msgs.trajectory.compliant_joint_trajectory import CompliantJointTrajectory
from robot_msgs.trajectory.conditional_joint_trajectory import (
    ConditionalJointTrajectory,
    SignalCondition,
    TrajectoryBranch,
    TrajectoryTrigger,
)
from robot_msgs.trajectory.image_trajectory import ImageTrajectory, ImageTrajectoryPoint
from robot_msgs.trajectory.imu_trajectory import ImuTrajectory, ImuTrajectoryPoint
from robot_msgs.trajectory.joint_limit_violation import (
    JointLimitViolation,
    joint_limit_violations,
)
from robot_msgs.trajectory.joint_impedance import JointImpedance
from robot_msgs.trajectory.joint_limits import (
    PHYSICAL,
    POSITION_KINDS,
    SOFTWARE,
    JointLimits,
    PositionKind,
)
from robot_msgs.trajectory.joint_trajectory import JointTrajectory, JointTrajectoryPoint
from robot_msgs.trajectory.path import Path
from robot_msgs.trajectory.path_tolerance import PathTolerance
from robot_msgs.trajectory.pose_trajectory import PoseTrajectory, PoseTrajectoryPoint
from robot_msgs.trajectory.servo_command_trajectory import (
    ServoCommandTrajectory,
    ServoCommandTrajectoryPoint,
)
from robot_msgs.trajectory.servo_state_trajectory import (
    ServoStateTrajectory,
    ServoStateTrajectoryPoint,
)
from robot_msgs.trajectory.time_repair import TimeRepair
from robot_msgs.trajectory.trajectory import (
    Trajectory,
    TrajectoryPoint,
    concatenate,
    point_class,
    sample,
    sample_fields,
)
from robot_msgs.trajectory.waypoint_type import WAYPOINT_TYPES, WaypointType
from robot_msgs.trajectory.wrench_trajectory import WrenchTrajectory, WrenchTrajectoryPoint

# isort: split
# WHY last: the waypoint module imports robot_msgs.manipulation, which imports JointLimits from
# this package; everything above must already be bound when it does.
from robot_msgs.trajectory.waypoint_trajectory import (
    SHAPES,
    ArmParams,
    HandParams,
    PathParams,
    PathShape,
    PointParams,
    Waypoint,
    WaypointParams,
    WaypointTrajectory,
    WaypointTrajectoryParams,
)
# WHY after waypoint_trajectory: grasp_params reads manipulation._common, whose package imports this one
from robot_msgs.trajectory.grasp_params import OPEN_MARGIN_M, GraspParams
from robot_msgs.trajectory.grasp_tolerance import GraspTolerance

__all__ = [
    "GraspParams",
    "GraspTolerance",
    "OPEN_MARGIN_M",
    "PHYSICAL",
    "ArmParams",
    "HandParams",
    "JointImpedance",
    "Path",
    "PathParams",
    "PathShape",
    "PathTolerance",
    "PointParams",
    "SHAPES",
    "Waypoint",
    "WaypointParams",
    "WaypointTrajectory",
    "WaypointTrajectoryParams",
    "WaypointType",
    "WAYPOINT_TYPES",
    "POSITION_KINDS",
    "SOFTWARE",
    "CompliantJointTrajectory",
    "ConditionalJointTrajectory",
    "ImageTrajectory",
    "ImageTrajectoryPoint",
    "ImuTrajectory",
    "ImuTrajectoryPoint",
    "JointLimitViolation",
    "JointLimits",
    "JointTrajectory",
    "JointTrajectoryPoint",
    "PoseTrajectory",
    "PoseTrajectoryPoint",
    "PositionKind",
    "ServoCommandTrajectory",
    "ServoCommandTrajectoryPoint",
    "ServoStateTrajectory",
    "ServoStateTrajectoryPoint",
    "SignalCondition",
    "TimeRepair",
    "Trajectory",
    "TrajectoryBranch",
    "TrajectoryPoint",
    "TrajectoryTrigger",
    "WrenchTrajectory",
    "WrenchTrajectoryPoint",
    "concatenate",
    "joint_limit_violations",
    "point_class",
    "sample",
    "sample_fields",
]
