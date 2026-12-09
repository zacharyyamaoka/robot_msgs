"""two_joint: the hwc/1 test fixture - a one-joint parent with one child sub-assembly (`wrist`), two joints in all.

Used by robot_msgs' own tests (tests/test_hardware_folder.py, tests/test_hardware_interface_identity.py) and as the
acceptance's `python -m robot_msgs.control.hardware_folder verify` target. Not a real robot: the part ids are real
robotparts ids so the shape matches a real folder, but no number here is a datasheet value.
"""

from robot_msgs.control import ComponentSpec, HardwareDescription, PartUse

HARDWARE = HardwareDescription(
    name="two_joint",
    version="v1",
    bus="fdcanusb:TESTBUS",
    components=(
        ComponentSpec(
            "shoulder",
            can_id=1,
            sign=1,
            offset_rad=0.0,
            frame="shoulder",
            parts=(PartUse("mjbots-moteus-r4-11", "driver"),),
            position_range=(-1.5, 1.5),
            home=0.25,
            identity={"uuid_prefix": "00000001"},
            sources={"can_id": "fixture"},
        ),
    ),
    transports={"fdcanusb:TESTBUS": "/dev/null"},
    settings={"period_s": 0.01},
    backends={"loopback": "loopback"},
    children=("wrist",),
    frame="base",
    sources={"bus": "fixture"},
)


def robot_description():
    """The nominal description stand-in: a plain mapping (robot_msgs keeps a description opaque)."""
    return {"name": "two_joint", "nominal": True}
