"""control — what crosses the seam between a controller and the servos it drives.

A controller loops: read a `ServoState`, emit a `ServoCommand`. The driver behind the seam (a
moteus board, a MuJoCo twin, a Damiao or RobStride motor) is the same interface on sim and real.

A routine that is a list of steps (homing, recovery) is a `JointCommandSequence`. Since 0.8 it is written
as three primitive step kinds (`Command`, `Delay`, `Condition`), built with the helper FUNCTIONS in
`robot_msgs.control.helpers` (`find_hardstop`, `move_to`, `stop_all`, ...), and run by the
`JointCommandController`: the one writer to the servos (stop, brake, hold, follow; one writer per joint; hold,
don't drop). The 0.3 `JointCommandSequenceController` still runs step sequences as before.

`robot_msgs.control.recipe` is the short way to write those helper calls: one vocabulary of keywords that say
what each number is (`pos`, `by`, `vel`, `max_tau`, `ff`, ...), a `Joint` that carries its defaults
(`J2.move_by(deg(20))`), a `Group` addressed all / a set / one (`Arm.stop()`, `Arm[ALL]`, `Arm["elbow"]`) and
tview-style text lines (`script("elbow> move_by 20deg")`). Same primitives; only `call` reads as written.

A `JointTable` is the thin Arm between them and the bus: joint name -> `Servo` (bus, CAN id,
sign, offset), so controllers address joints by name and only the table knows a CAN id. A `HardwareInterface` is that table in
front of a backend (`HardwareDeployment`: ``HardwareInterface(UR5E, backend="sim")`` / ``"real"``; `Arm` is its deprecated name), and a simulated `ServoState`
carries the simulator's `GroundTruth` in `truth` (None on real).

Joint names are cell-unique slash paths (`robot_msgs.control.joint_path`): an arm's table names `shoulder`,
`JointTable.mounted("right_arm")` makes it `right_arm/shoulder`, `JointTable.combine` joins arms into one cell
table, and `select(command, "right_arm")` is the same joint-named message viewed at one level (all / a set / one).
"""

from robot_msgs.control.ground_truth import GroundTruth
from robot_msgs.control.servo_state import ServoState

# isort: split
# WHY after ServoState: servo_command imports ServoState for `from_state`.
from robot_msgs.control.servo_command import SERVO_MODES, ServoCommand
from robot_msgs.control.servo_config import ServoConfig, ServoSettings  # ServoSettings: deprecated alias (0.37)

# isort: split
# WHY after ServoCommand: joint_path and joint_table filter / map ServoCommand / ServoState.
from robot_msgs.control import joint_path
from robot_msgs.control.joint_path import add_prefix, is_under, join_path, select, split_path, strip_prefix
from robot_msgs.control.joint_table import JointTable, Servo, parse_servo_key, servo_key

# isort: split
from robot_msgs.control.arm import Arm, ArmBackend, ArmDeployment  # deprecated aliases (2026-11-28)
from robot_msgs.control.transports import Transports
from robot_msgs.control.device_address import (
    DEVICE_ADDRESS_TYPES,
    Block,
    Can,
    Cpu,
    DeviceAddress,
    Ethernet,
    Host,
    Hwmon,
    Memory,
    NetworkInterface,
    Pci,
    Serial,
    Usb,
    address_key,
    matches,
    parse_address_key,
)
# WHY after device_address: a CanBusStatus names its adapter by DeviceAddress (0.31).
from robot_msgs.control.can_bus_status import CAN_BUS_STATES, CanBusStatus
from robot_msgs.control.can_bus_config import CanBusConfig, CanBusSettings  # CanBusSettings: deprecated alias (0.37)
from robot_msgs.control.joint_physics import JointPhysics  # 0.34: robot_models' joint_model settings
from robot_msgs.control.switch import SwitchCommand, SwitchConfig, SwitchSettings, SwitchState  # 0.35: robot_drivers' switch outside
from robot_msgs.control.hardware_interface import (
    BackendConfig,
    BackendUnavailable,
    HardwareBackend,
    HardwareDeployment,
    HardwareInterface,
)

# isort: split
# WHY after HardwareInterface: hardware component contract v1 (hwc/1, PEP 0003) - the folder, its types, the live stream and
# the verbs; hardware_description reads robot.RobotConfig lazily, verbs act through a HardwareInterface.
from robot_msgs.control.part_use import PART_ROLES, PartUse
from robot_msgs.control.component_spec import COMPONENT_KINDS, ComponentSpec
from robot_msgs.control.hardware_description import HardwareDescription
from robot_msgs.control.sample import SAMPLE_CHANNELS, Sample
from robot_msgs.control.component import CONTRACT_VERSION, STATE_UNITS, components, samples
from robot_msgs.control import verbs

_HARDWARE_FOLDER_NAMES = ("HardwareFolder", "LockMismatch", "folder_hash", "load_hardware_folder", "write_lock")


def __getattr__(name: str):
    # WHY lazy (PEP 562): `python -m robot_msgs.control.hardware_folder` (the folder CLI) runs that module as __main__; an
    # eager import here would load it a second time first (runpy's "found in sys.modules" warning, two LockMismatch classes).
    if name in _HARDWARE_FOLDER_NAMES:
        from robot_msgs.control import hardware_folder  # noqa: PLC0415

        return getattr(hardware_folder, name)
    raise AttributeError(f"module 'robot_msgs.control' has no attribute {name!r}")

# isort: split
from robot_msgs.control import helpers
from robot_msgs.control.controller_manager import ControllerManager, ManagerTick
from robot_msgs.control.joint_command import (
    ALL_JOINTS,
    MODES,
    DoneWhen,
    EffortStall,
    Elapsed,
    JointCommand,
    JointCommandSequence,
    JointCommandStep,
    Reached,
    Settled,
    Stall,
)
from robot_msgs.control.joint_command_controller import (
    Event,
    FollowRequest,
    HardstopReport,
    JointCommandController,
    ZeroReport,
    JointCommandResult,
    JointCommandTick,
    SampledFollower,
    CommandFollower,
    default_follower,
)
from robot_msgs.control.primitives import (
    PRIMITIVES,
    Command,
    Condition,
    Delay,
    FailWhen,
    FollowEnded,
    InCollision,
    Record,
    Reduce,
    TravelEnd,
    ZeroCrossing,
)
from robot_msgs.control.sequence_controller import (
    JointCommandSequenceController,
    JointController,
    StepEvent,
)

from robot_msgs.control.trigger import ConveyorCommand, Detector, Emit, SignalCondition, SignalDelta, WaitFor
from robot_msgs.control.hw_sequence import (
    CAMERA, CONVEYOR, DEVICE_KINDS, GRIPPER, JOINTS, SENSOR, TRIGGER, Configure, DeviceKind, GripperCommand,
    HwCommandSequence, HwStep, check, signal_address, summarize,
)
from robot_msgs.control.recording import CaptureRecord, ConfigurationRecord, Recording, TriggerRecord
from robot_msgs.control.run import SequenceRun, run_hw_sequence, run_sequence
from robot_msgs.sensor.capture import Capture

# isort: split
# WHY last: recipe is a way to WRITE helpers' primitives (short keywords, Joint, Group, text lines).
from robot_msgs.control import recipe

__all__ = [
    "COMPONENT_KINDS",
    "CONTRACT_VERSION",
    "ComponentSpec",
    "HardwareDescription",
    "HardwareFolder",
    "LockMismatch",
    "PART_ROLES",
    "PartUse",
    "SAMPLE_CHANNELS",
    "STATE_UNITS",
    "Sample",
    "components",
    "folder_hash",
    "load_hardware_folder",
    "samples",
    "verbs",
    "write_lock",
    "CAMERA",
    "CONVEYOR",
    "DEVICE_KINDS",
    "GRIPPER",
    "JOINTS",
    "SENSOR",
    "TRIGGER",
    "ConveyorCommand",
    "Detector",
    "Emit",
    "SignalCondition",
    "SignalDelta",
    "TriggerRecord",
    "WaitFor",
    "signal_address",
    "Capture",
    "CaptureRecord",
    "ConfigurationRecord",
    "Configure",
    "DeviceKind",
    "GripperCommand",
    "HwCommandSequence",
    "HwStep",
    "Recording",
    "check",
    "run_hw_sequence",
    "summarize",
    "ALL_JOINTS",
    "Arm",
    "HardwareBackend",
    "HardwareDeployment",
    "HardwareInterface",
    "ArmBackend",
    "ArmDeployment",
    "BackendConfig",
    "BackendUnavailable",
    "Transports",
    # device addresses (0.28): which physical device a driver claims, over any transport; (0.30) a computer and its parts
    "DEVICE_ADDRESS_TYPES",
    "Block",
    "Can",
    "Cpu",
    "DeviceAddress",
    "CAN_BUS_STATES",
    "CanBusConfig",
    "CanBusSettings",
    "CanBusStatus",
    "JointPhysics",
    "SwitchCommand",
    "SwitchConfig",
    "SwitchSettings",
    "SwitchState",
    "Ethernet",
    "Host",
    "Hwmon",
    "Memory",
    "NetworkInterface",
    "Pci",
    "Serial",
    "Usb",
    "address_key",
    "matches",
    "parse_address_key",
    "GroundTruth",
    "Command",
    "Condition",
    "ControllerManager",
    "Delay",
    "Event",
    "FailWhen",
    "FollowEnded",
    "FollowRequest",
    "HardstopReport",
    "InCollision",
    "JointCommandController",
    "JointCommandResult",
    "JointCommandTick",
    "JointTable",
    "ManagerTick",
    "PRIMITIVES",
    "Record",
    "Reduce",
    "SampledFollower",
    "CommandFollower",
    "default_follower",
    "SequenceRun",
    "run_sequence",
    "TravelEnd",
    "ZeroCrossing",
    "ZeroReport",
    "helpers",
    "MODES",
    "DoneWhen",
    "Elapsed",
    "JointCommand",
    "JointCommandSequence",
    "JointCommandSequenceController",
    "JointCommandStep",
    "JointController",
    "Reached",
    "SERVO_MODES",
    "Servo",
    "ServoCommand",
    "ServoConfig",
    "ServoSettings",
    "ServoState",
    "add_prefix",
    "is_under",
    "join_path",
    "joint_path",
    "select",
    "split_path",
    "strip_prefix",
    "Settled",
    "EffortStall",
    "Stall",
    "StepEvent",
    "parse_servo_key",
    "recipe",
    "servo_key",
]
