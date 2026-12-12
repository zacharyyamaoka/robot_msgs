"""CompressedImage (0.39): a camera's own encoded frame, the bytes kept as sent (sensor_msgs/CompressedImage)."""

from __future__ import annotations

import numpy as np
import pytest

from robot_msgs._like_keras import catalogue
from robot_msgs.sensor import CompressedImage, Image
from robot_msgs.std import Header

JPEG_HEAD = bytes([0xFF, 0xD8, 0xFF, 0xE0])


def test_bytes_become_a_frozen_uint8_array() -> None:
    frame = CompressedImage(data=JPEG_HEAD + b"\x00" * 8 + b"\xff\xd9", header=Header(1_765_000_000.5, "cam"))
    assert frame.data.dtype == np.uint8 and frame.data.ndim == 1 and not frame.data.flags.writeable
    assert frame.format == "jpeg" and frame.tobytes()[:2] == b"\xff\xd8"
    assert frame.type_name == "sensor/CompressedImage"


@pytest.mark.parametrize("data", [np.zeros((2, 2), np.uint8), np.zeros(4, np.float64)])
def test_refuses_anything_but_1d_bytes(data) -> None:
    with pytest.raises(ValueError):
        CompressedImage(data=data)


def test_the_catalogue_carries_its_bytes_as_raw_bytes() -> None:
    spec = catalogue()
    assert spec["types"]()["sensor/CompressedImage"] is CompressedImage
    assert ("sensor/CompressedImage", "data") in {tuple(pair) for pair in spec["shaped_arrays"]}


def test_decode_gives_the_pixels() -> None:
    cv2 = pytest.importorskip("cv2")
    pixels = np.zeros((16, 24, 3), np.uint8)
    pixels[..., 2] = 200  # red in bgr
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    frame = CompressedImage(data=encoded.ravel(), header=Header(1.0, "cam"))
    image = frame.decode()
    assert isinstance(image, Image) and image.encoding == "bgr8" and image.data.shape == (16, 24, 3)
    assert abs(int(image.data[..., 2].mean()) - 200) < 4 and image.header == frame.header
    assert frame.decode("rgb8").data[0, 0, 0] == image.data[0, 0, 2]


def test_like_keras_round_trip() -> None:
    """Through like_keras' wire codec (an LKF frame) and back: same bytes, same format and stamp, registry name
    "sensor/CompressedImage". Skips where like_keras is not installed (robot_msgs never depends on it)."""
    codec = pytest.importorskip("like_keras.codec")
    from like_keras import catalogue as lk_catalogue

    assert lk_catalogue.lookup("sensor/CompressedImage") is CompressedImage
    sent = CompressedImage(data=np.frombuffer(JPEG_HEAD + bytes(range(200)) + b"\xff\xd9", np.uint8),
                           format="jpeg", header=Header(1_765_000_000.123456, "obsbot_optical"))
    frame = codec.lkf(sent)
    assert len(frame) < sent.data.size + 400  # raw bytes on the wire, not 8 bytes a float each
    got = codec.decode(frame, CompressedImage)
    assert got == sent and got.data.dtype == np.uint8 and got.tobytes() == sent.tobytes()
