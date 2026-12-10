"""JointState — the measured state of a set of named joints. Mirrors sensor_msgs/JointState."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from robot_msgs import _core
from robot_msgs._core import (
    _FLOAT64,
    _OWNED,
    FACTORY,
    Array,
    FrozenDict,
    Msg,
    _np_array,
    _weak,
    frozen_array,
)
from robot_msgs.std import Header
from robot_msgs.std.header import default_header

_new = object.__new__


def _column_error(field_name: str, values: Array, count: int) -> None:
    if values.ndim != 1:
        raise ValueError(f"JointState.{field_name} must be 1-D, got shape {values.shape}")
    raise ValueError(f"JointState.{field_name} has {len(values)} values, name has {count}")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class JointState(Msg):
    """`position[i]` (rad or m), `velocity[i]` and `effort[i]` belong to joint `name[i]`.

    `velocity` and `effort` are `None` when not measured (ROS sends empty arrays).
    """

    name: tuple[str, ...]
    position: Array
    velocity: Array | None = None
    effort: Array | None = None
    header: Header = field(default_factory=default_header)

    # WHY a hand-written __init__ (0.33; Zach, 2026-12-10, "why does building messages cost
    # microseconds"): a JointState is built on every control tick. The generated one set every
    # field, then __post_init__ converted and set four of them again, through a helper call per
    # array. This one converts and checks first (same order, same errors), freezes a list the way
    # `frozen_array` does (written out: the calls were a third of the cost), and sets each field
    # once, in field order, so repr, ==, hash, to_dict, pickle and the signature are unchanged
    # (tests/test_construction_parity.py). @dataclass keeps an __init__ the class defines.
    def __init__(
        self,
        *,
        name: tuple[str, ...],
        position: Array,
        velocity: Array | None = None,
        effort: Array | None = None,
        header: Header = FACTORY,  # type: ignore[assignment]
    ):
        names = tuple(name)
        if names is name:  # an exact tuple comes back as itself; a message holds its own tuple
            names = (*names,)  # (one tuple shared by two messages would pickle differently)
        for joint in names:  # str() of an exact str is itself: convert only when one is not
            if type(joint) is not str:
                names = tuple(map(str, names))
                break
        count = len(names)
        if count > 1 and len(set(names)) != count:
            duplicates = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"JointState.name has duplicate names: {duplicates}")
        # `frozen_array(values)`, inlined for a list: copy to float64, freeze, own.
        if type(position) is list:
            position = _np_array(position, _FLOAT64)
            position.setflags(False)
            _OWNED[id(position)] = _weak(position)
        else:
            position = frozen_array(position)
        if velocity is not None:
            if type(velocity) is list:
                velocity = _np_array(velocity, _FLOAT64)
                velocity.setflags(False)
                _OWNED[id(velocity)] = _weak(velocity)
            else:
                velocity = frozen_array(velocity)
        if effort is not None:
            if type(effort) is list:
                effort = _np_array(effort, _FLOAT64)
                effort.setflags(False)
                _OWNED[id(effort)] = _weak(effort)
            else:
                effort = frozen_array(effort)
        if len(_OWNED) > _core._owned_sweep_at:
            _core._sweep_owned()
        if position.ndim != 1 or len(position) != count:
            _column_error("position", position, count)
        if velocity is not None and (velocity.ndim != 1 or len(velocity) != count):
            _column_error("velocity", velocity, count)
        if effort is not None and (effort.ndim != 1 or len(effort) != count):
            _column_error("effort", effort, count)
        fields = self.__dict__
        fields["name"] = names
        fields["position"] = position
        fields["velocity"] = velocity
        fields["effort"] = effort
        if header is FACTORY:  # default_header(), inlined
            header = _new(Header)
            header_fields = header.__dict__
            header_fields["stamp"] = 0.0
            header_fields["frame_id"] = ""
            header_fields["meta"] = FrozenDict()
        fields["header"] = header

    __init__.__annotations__["return"] = None  # the generated __init__'s `-> None`, not the string

    def __post_init__(self) -> None:
        # Only a dataclass subclass's generated __init__ calls this: normalise the same way.
        JointState.__init__(
            self, name=self.name, position=self.position, velocity=self.velocity,
            effort=self.effort, header=self.header,
        )

    def __len__(self) -> int:
        return len(self.name)

    def index_of(self, name: str) -> int:
        try:
            return self.name.index(name)
        except ValueError:
            raise KeyError(f"JointState has no joint named {name!r}; joints: {self.name}") from None

    def position_of(self, name: str) -> float:
        return float(self.position[self.index_of(name)])

    def as_dict(self) -> dict[str, float]:
        """Joint name → position."""
        return {n: float(p) for n, p in zip(self.name, self.position, strict=True)}

    def select(self, names: Sequence[str]) -> JointState:
        """The named joints, in the order given."""
        order = [self.index_of(n) for n in names]
        return self.replace(
            name=tuple(names),
            position=self.position[order],
            velocity=None if self.velocity is None else self.velocity[order],
            effort=None if self.effort is None else self.effort[order],
        )

    def compare(self, measured: JointState) -> Any:
        """`measured` against this one as the reference → a `robot_msgs.compare.Comparison`.

        Values only (stamps ignored), as one-sample streams; see `robot_msgs.compare.compare`.
        """
        from robot_msgs.compare import compare

        return compare(self, measured)
