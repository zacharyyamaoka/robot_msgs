"""behavior — what a behaviour tree exposes about itself.

`BTState` is the tree's state at one instant (node statuses, blackboard, tick, clock), so a tree
sits in a `RobotState` beside the joints and the camera like any other component. `BTStatusChange`
(one node's transition) and `BTBlackboard` (the board as JSON text) are its trace as messages, for
a recorder.
"""

from robot_msgs.behavior.bt_blackboard import BTBlackboard
from robot_msgs.behavior.bt_state import FAILURE, IDLE, RUNNING, STATUSES, SUCCESS, BTState
from robot_msgs.behavior.bt_status_change import BTStatusChange

__all__ = ["BTBlackboard", "BTState", "BTStatusChange", "FAILURE", "IDLE", "RUNNING", "STATUSES", "SUCCESS"]
