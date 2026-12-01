"""Replication — copy matching data from one store to another."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import integer, name


@dataclass(frozen=True, eq=False, repr=False)
class Replication(Msg):
    """Copy what matches `filter` from store `source` to store `dest`, at most
    `max_bytes_per_s`, before lower-`priority` replications.

    - `filter`: a condition on event labels, as text the backend evaluates (``"trigger_id ==
      'claw_closed_on_nothing'"``); empty copies everything. ReductStore's conditional
      replication ``when`` is the reference.
    - `priority`: higher goes first when the uplink is shared.
    - `max_bytes_per_s`: the bandwidth cap (bytes/s, > 0).
    """

    source: str
    dest: str
    max_bytes_per_s: int
    filter: str = ""
    priority: int = 0

    def __post_init__(self) -> None:
        set_field(self, "source", name("Replication", "source", self.source))
        set_field(self, "dest", name("Replication", "dest", self.dest))
        if self.dest == self.source:
            raise ValueError(f"Replication.dest must differ from source, both are {self.dest!r}")
        set_field(
            self,
            "max_bytes_per_s",
            integer("Replication", "max_bytes_per_s", self.max_bytes_per_s, minimum=1),
        )
        set_field(self, "filter", str(self.filter))
        set_field(self, "priority", integer("Replication", "priority", self.priority))

    def predicate(self):
        """`filter` compiled by the shared grammar (`robot_msgs.data.predicate`); ValueError if it is free text.

        WHY on use, not at construction: `filter` was free text before the grammar existed (2026-11-30, PEP 0001);
        refusing it at construction would break every policy written before. Executors call this.
        """
        from robot_msgs.data import predicate

        return predicate.compile(self.filter)

