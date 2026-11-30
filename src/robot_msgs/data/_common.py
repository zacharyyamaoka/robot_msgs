"""Validators the data-management types share. Every refusal names `Owner.field`."""

from __future__ import annotations

import math
from typing import Any

from robot_msgs.geometry.vector3 import finite_float


def name(owner: str, field: str, value: Any) -> str:
    """`value` as a non-empty string; an empty or whitespace-only one is refused."""
    text = str(value)
    if not text.strip():
        raise ValueError(f"{owner}.{field} must be a non-empty string, got {value!r}")
    return text


def non_negative_seconds(owner: str, field: str, value: Any) -> float:
    number = finite_float(owner, field, value)
    if number < 0.0:
        raise ValueError(f"{owner}.{field} must be >= 0, got {number}")
    return float(number)


def integer(owner: str, field: str, value: Any, *, minimum: int | None = None) -> int:
    """`value` as an int (a bool or a float is refused, even 2.0), at least `minimum`."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{owner}.{field} must be an int, got {type(value).__name__} {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{owner}.{field} must be >= {minimum}, got {value}")
    return int(value)


def finite(owner: str, field: str, value: Any) -> float:
    return float(finite_float(owner, field, value))


def positive_or_none(owner: str, field: str, value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{owner}.{field} must be a finite number > 0 or None, got {value!r}")
    return number


def tuple_of(owner: str, field: str, value: Any, kind: type) -> tuple:
    """`value` as a tuple whose every item is a `kind`."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise TypeError(f"{owner}.{field} must be a tuple of {kind.__name__}, got {value!r}")
    items = tuple(value)
    for item in items:
        if not isinstance(item, kind):
            raise TypeError(
                f"{owner}.{field} must hold only {kind.__name__}, got {type(item).__name__}"
            )
    return items
