"""robot_msgs as a like_keras message catalogue, without importing like_keras.

like_keras finds message packages through the entry-point group ``like_keras.catalogues``
(pyproject.toml declares ``robot_msgs = "robot_msgs._like_keras:catalogue"``). What the entry
point names returns a plain dict, the spec like_keras documents in ``like_keras/catalogue.py``:
the registry, how to tell a message, the JSON round-trip and the zero-copy constructor.

WHY a dict of callables, not a class from like_keras: robot_msgs depends on nothing above it, so
the two packages agree on key names only.
"""

from __future__ import annotations

from typing import Any


def catalogue() -> dict[str, Any]:
    import robot_msgs
    from robot_msgs._core import Msg, adopt, deprecated_names, from_dict, message_types, to_dict

    def types() -> dict:
        # WHY the deprecated names too (0.37, Settings -> Config): a recording or a peer that still says
        # "sensor/CameraSettings" resolves to the same class as "sensor/CameraConfig" (like_keras.catalogue.lookup)
        return {**deprecated_names(), **message_types()}

    return {
        "name": "robot_msgs",
        "version": robot_msgs.__version__,
        "types": types,
        "base": Msg,
        "to_dict": to_dict,
        "from_dict": from_dict,
        "adopt": adopt,
        # WHY listed: ServoState.fault is annotated as a plain Array and kept as int64 (its
        # __post_init__ coerces it), so a wire layout read from the annotation alone would send
        # float64.
        "int64_arrays": [("control/ServoState", "fault")],
        # WHY listed (like_keras CONTRACT §15 A76, 2026-12-11): Image.data keeps the dtype its encoding
        # names (uint8 for rgb8, uint16 for 16UC1, float32 for 32FC1) and its (H, W[, C]) shape, neither
        # of which the annotation says; as a plain array it went as flat float64 and Image refused it
        # on the way back (RobotDx's camera page, robot_drivers' D4 rung).
        # CompressedImage.data (0.39) is listed for the same reason: its uint8 bytes travel as raw bytes, not float64.
        "shaped_arrays": [("sensor/Image", "data"), ("sensor/CompressedImage", "data")],
    }
