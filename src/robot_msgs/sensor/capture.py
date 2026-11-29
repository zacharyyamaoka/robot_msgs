"""A blocking acquisition named by its recording tag."""

from dataclasses import dataclass

from robot_msgs._core import Msg


@dataclass(frozen=True, eq=False, repr=False)
class Capture(Msg):
    """Capture one frame and store the observation under a unique tag in the recording."""

    tag: str

    def __post_init__(self) -> None:
        if not isinstance(self.tag, str) or not self.tag.strip():
            raise ValueError("Capture.tag must be a non-empty string")
