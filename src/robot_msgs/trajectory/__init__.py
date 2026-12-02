"""trajectory — samples at strictly increasing times; one entity, many views.

Beside `JointTrajectory` and `PoseTrajectory`, every stream a robot records is one: what servos
report (`ServoStateTrajectory`) and are sent (`ServoCommandTrajectory`), an IMU (`ImuTrajectory`),
an F/T sensor (`WrenchTrajectory`) and a camera (`ImageTrajectory`). A JointState log is a
`JointTrajectory.from_joint_states(states)`. A plan with triggers and decision-point branches on
top of a plain JointTrajectory is a `ConditionalJointTrajectory` (it flattens back to a plain one); one with per-joint stiffness, damping and max_effort on
top is a `CompliantJointTrajectory` (`nominal()` reduces it to a plain one).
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
from robot_msgs.trajectory.joint_limits import (
    PHYSICAL,
    POSITION_KINDS,
    SOFTWARE,
    JointLimits,
    PositionKind,
)
from robot_msgs.trajectory.joint_trajectory import JointTrajectory, JointTrajectoryPoint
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
from robot_msgs.trajectory.wrench_trajectory import WrenchTrajectory, WrenchTrajectoryPoint

__all__ = [
    "PHYSICAL",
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
