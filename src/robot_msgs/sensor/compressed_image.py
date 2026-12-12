"""CompressedImage — a picture still in the camera's own encoding. Mirrors sensor_msgs/CompressedImage."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from robot_msgs._core import Array, Msg, frozen_array, set_field
from robot_msgs.std import Header
from robot_msgs.std.header import default_header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CompressedImage(Msg):
    """The encoded bytes of one picture, as the sensor sent them (a UVC camera's MJPEG frame is a whole JPEG).

    `data` is a 1-D uint8 array of the encoded bytes; `format` names the encoding the way sensor_msgs/CompressedImage
    and foxglove.CompressedImage do ("jpeg", "png", ...). `header.stamp` is the capture time (UNIX epoch seconds).

    WHY a message of its own (2026-12-11, RobotDx "Foxglove-level latency"): a 1080p camera publishing raw bgr8 sends
    6 MB a frame and pays a decode and a re-encode before a browser can paint it; its own JPEG is ~100-300 kB and
    paints as is. Decode where the pixels are needed (`decode()`, OpenCV), never on the way.
    """

    data: Array
    format: str = "jpeg"
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        data = self.data
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = np.frombuffer(data, dtype=np.uint8)
        data = frozen_array(data, dtype=None)
        if data.dtype != np.uint8:
            raise ValueError(f"CompressedImage.data has dtype {data.dtype}; it holds encoded bytes (uint8)")
        if data.ndim != 1:
            raise ValueError(f"CompressedImage.data must be 1-D (the encoded bytes), got shape {data.shape}")
        set_field(self, "data", data)
        set_field(self, "format", str(self.format))

    def tobytes(self) -> bytes:
        """The encoded bytes (a copy), e.g. to write a .jpg file."""
        return self.data.tobytes()

    def decode(self, encoding: str = "bgr8"):  # -> Image
        """The pixels as a robot_msgs Image ("bgr8" or "rgb8"), same header. Needs OpenCV (opencv-python), imported here
        only: robot_msgs itself depends on numpy alone."""
        if encoding not in ("bgr8", "rgb8"):
            raise ValueError(f"CompressedImage.decode: encoding must be 'bgr8' or 'rgb8', got {encoding!r}")
        import cv2

        from robot_msgs.sensor.image import Image

        pixels = cv2.imdecode(np.asarray(self.data), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError(f"CompressedImage.decode: {self.data.size} bytes of {self.format!r} did not decode")
        if encoding == "rgb8":
            pixels = np.ascontiguousarray(pixels[..., ::-1])
        return Image(data=pixels, encoding=encoding, header=self.header)
