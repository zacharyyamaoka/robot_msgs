"""Trigger — a condition that saves a window, within a daily budget."""

from __future__ import annotations

from dataclasses import dataclass

from robot_msgs._core import Msg, set_field
from robot_msgs.data._common import integer, name
from robot_msgs.data.window import Window
from robot_msgs.geometry.vector3 import expect_type


@dataclass(frozen=True, eq=False, repr=False)
class Trigger(Msg):
    """When `when` holds, keep `window` around it; at most `budget_per_day` windows a day.

    - `id`: the name every `Event` it raises carries in `trigger_id`.
    - `when`: the condition, as text the deployment evaluates: a predicate over live signals
      (``"claw.closed and not claw.holding"``) or a disagreement between two models (``"hsi !=
      rgb"``). Intent only: no expression language is implied.
    - `budget_per_day`: windows kept per UTC day of the event clock (>= 0). A burst of events
      inside one merged window spends one. WHY a budget: a trigger that fires all day must not
      fill the store or the uplink (Tesla's data-engine triggers are budgeted the same way).
    """

    id: str
    when: str
    window: Window
    budget_per_day: int

    def __post_init__(self) -> None:
        set_field(self, "id", name("Trigger", "id", self.id))
        set_field(self, "when", name("Trigger", "when", self.when))
        expect_type("Trigger.window", self.window, Window)
        set_field(
            self,
            "budget_per_day",
            integer("Trigger", "budget_per_day", self.budget_per_day, minimum=0),
        )

    def predicate(self):
        """`when` compiled by the shared grammar (`robot_msgs.data.predicate`); ValueError if it is free text.

        WHY on use, not at construction: `when` was free text before the grammar existed (2026-11-30, PEP 0001);
        refusing it at construction would break every policy written before. Executors call this.
        """
        from robot_msgs.data import predicate

        return predicate.compile(self.when)

