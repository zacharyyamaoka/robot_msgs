"""RecordingPolicy — everything a site records, keeps and offloads, in one value."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import tuple_of
from robot_msgs.data.channel import Channel
from robot_msgs.data.fidelity import Fidelity
from robot_msgs.data.replication import Replication
from robot_msgs.data.retention import Retention
from robot_msgs.data.trigger import Trigger
from robot_msgs.geometry.vector3 import expect_type


@dataclass(frozen=True, eq=False, repr=False)
class RecordingPolicy(Msg):
    """Record `channels` at `always` fidelity into a ring bounded by `ring`; keep full-fidelity
    windows when a `triggers` entry fires; copy kept data off-site by `offload`.

    WHY one value: changing what a site records is then a software update like any other, shipped
    as an artifact and rolled out replay → canary → fleet (vault note "The Outside View",
    2026-11-30, §2.4). Channel names and trigger ids are unique.
    """

    channels: tuple[Channel, ...]
    always: Fidelity
    ring: Retention
    triggers: tuple[Trigger, ...] = ()
    offload: tuple[Replication, ...] = ()

    def __post_init__(self) -> None:
        channels = tuple_of("RecordingPolicy", "channels", self.channels, Channel)
        _unique("channels", [channel.name for channel in channels])
        set_field(self, "channels", channels)
        expect_type("RecordingPolicy.always", self.always, Fidelity)
        expect_type("RecordingPolicy.ring", self.ring, Retention)
        triggers = tuple_of("RecordingPolicy", "triggers", self.triggers, Trigger)
        _unique("triggers", [trigger.id for trigger in triggers])
        set_field(self, "triggers", triggers)
        set_field(
            self, "offload", tuple_of("RecordingPolicy", "offload", self.offload, Replication)
        )

    def trigger(self, trigger_id: str) -> Trigger:
        """The trigger named `trigger_id`; KeyError if the policy has none."""
        for trigger in self.triggers:
            if trigger.id == trigger_id:
                return trigger
        raise KeyError(f"RecordingPolicy has no trigger {trigger_id!r}")


def _unique(field: str, names: list[str]) -> None:
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"RecordingPolicy.{field} repeats {repeated}")
