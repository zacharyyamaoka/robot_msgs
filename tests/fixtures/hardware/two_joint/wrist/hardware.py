"""two_joint/wrist: the fixture's child sub-assembly, one prismatic joint on the parent's bus."""

from robot_msgs.control import ComponentSpec, HardwareDescription

HARDWARE = HardwareDescription(
    name="wrist",
    version="v1",
    bus="fdcanusb:TESTBUS",
    components=(ComponentSpec("slide", can_id=2, sign=-1, offset_rad=0.1, kind="prismatic", position_range=(0.0, 0.2)),),
)
