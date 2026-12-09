"""PartUse — one catalogue part a hardware component is built from, by its robotparts id (hwc/1, PEP 0003).

WHY an id and never a number (Zach's datasheet rule, robotparts = the McMaster-style catalogue): a torque limit, a gear ratio
or a winding temperature retyped here would drift from the datasheet it came from. A consumer that needs a number looks the
part up in robotparts by `part_id`; robot_msgs stays stdlib + dataclass_values and imports no catalogue.
"""

from __future__ import annotations

from dataclasses import dataclass

PART_ROLES: tuple[str, ...] = ("driver", "motor", "gearbox", "encoder", "sensor")
"""What a part does in its component: the board that drives it, the motor, a gearbox, an encoder, a sensor."""


@dataclass(frozen=True)
class PartUse:
    """`part_id` (a robotparts id, e.g. ``"mjbots-moteus-r4-11"``) used as `role` (one of `PART_ROLES`), with a free `note`
    (e.g. ``"assumed: the bundle says moteus_r45"``). Holds no datasheet numbers."""

    part_id: str
    role: str
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.part_id, str) or not self.part_id:
            raise ValueError(f"PartUse.part_id must be a non-empty robotparts id, got {self.part_id!r}")
        if self.role not in PART_ROLES:
            raise ValueError(f"PartUse.role {self.role!r} is not one of {PART_ROLES}")
        object.__setattr__(self, "note", str(self.note))


__all__ = ["PART_ROLES", "PartUse"]
