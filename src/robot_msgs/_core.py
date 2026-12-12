"""What every message shares: the `Msg` base, read-only arrays, value equality, dict round-trips.

A message is an immutable value. Its numbers live in read-only numpy arrays, so a message can
hand out views of its data (slices, rows, whole columns) without copying and without anyone
being able to change it underneath you.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import types
import typing
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ClassVar, TypeVar

import numpy as np
from dataclass_values import Value

Array = np.ndarray
"""Annotation alias for array fields. Arrays inside messages are always read-only."""

M = TypeVar("M", bound="Msg")

_REGISTRY: dict[str, type[Msg]] = {}

# WHY a second table (0.37, Zach 2026-12-11: "get rid of settings ... settings are just configuration"): a renamed type's
# old registry name ("sensor/CameraSettings") still decodes to the new class, so recordings and peers written before the
# rename keep loading. `message_types()` lists only the current names; `deprecated_names()` holds the old ones.
# Keep every entry: the old names are in recordings and MCAP files on disk (data), even after the Python aliases go (0.38).
_ALIASES: dict[str, str] = {}


def alias_name(old: str, new: str) -> None:
    """Make the registry name `old` resolve to the class registered as `new` (a renamed message type)."""
    _ALIASES[old] = new


def resolve_type(name: str) -> type[Msg] | None:
    """The class behind a registry name, current or deprecated; None when no type has it."""
    found = _REGISTRY.get(name)
    if found is None and name in _ALIASES:
        found = _REGISTRY.get(_ALIASES[name])
    return found


def deprecated_names() -> dict[str, type[Msg]]:
    """Every deprecated registry name and the class it now resolves to."""
    return {old: _REGISTRY[new] for old, new in _ALIASES.items() if new in _REGISTRY}

# Arrays this library allocated and froze itself: id(array) -> weak reference to it. Only their
# views may skip the defensive copy: a caller's own read-only array could be flipped back to
# writeable by its owner.
# WHY a plain dict of callback-free weak references, not a `weakref.WeakValueDictionary` (until
# 0.33): the dictionary's per-entry KeyedRef and its removal callback were most of what building a
# small message cost (Zach, 2026-12-10, "why does building messages cost microseconds"). A dead
# entry now stays until `_sweep_owned` drops it; it can never vouch for a new array that reuses its
# id, because `_is_owned` checks the reference still points at that very array. Same answers, so
# the same arrays are kept or copied. A sweep racing another thread's insert can at worst forget an
# owned array, which then costs one defensive copy, never a shared writeable buffer.
_OWNED: dict[int, weakref.ref[np.ndarray]] = {}
_OWNED_SWEEP_FLOOR = 4096
_owned_sweep_at = _OWNED_SWEEP_FLOOR
_weak = weakref.ref
_FLOAT64 = np.dtype(np.float64)
_np_array = np.array


def frozen_array(value: Any, dtype: Any = np.float64) -> np.ndarray:
    """Return `value` as a read-only array nobody else can mutate.

    Copies, unless `value` is already a view onto memory this library froze (a slice or row
    of another message's array). WHY: slicing a trajectory must stay O(1), never a copy.
    `dtype=None` keeps the input's dtype (labels, ints, bools in trajectory channels).
    """
    if isinstance(value, np.ndarray):
        if (
            (dtype is None or value.dtype == (_FLOAT64 if dtype is np.float64 else np.dtype(dtype)))
            and not value.flags.writeable
            and _is_owned(value)
        ):
            return value
    # WHY positional, and `np.array` copies by default: keyword parsing was a visible share here.
    array = _np_array(value, dtype)
    # freeze_new, inlined: this is the hot path of every message with an array.
    array.setflags(False)  # WHY positional: half the cost of write=False (keyword parsing)
    _OWNED[id(array)] = _weak(array)
    if len(_OWNED) > _owned_sweep_at:
        _sweep_owned()
    return array


class _Factory:
    """Default of a hand-written ``__init__`` argument whose field has a ``default_factory``.

    Prints as ``<factory>``, as the sentinel in a dataclass-generated ``__init__`` does, so
    ``inspect.signature`` reads the same."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<factory>"


FACTORY = _Factory()


def adopt(array: np.ndarray) -> np.ndarray:
    """Hand `array` to robot_msgs without a copy: a message built from it, or from any view of it,
    keeps it as it is. Returns `array` itself.

    For memory nobody writes again: numpy views over a received buffer (an Arrow column, a socket
    frame, shared memory), or an array you just filled. A read-only array is kept as it is; a
    writeable one that owns its memory is frozen in place (`array.flags.writeable` turns False).
    Adopting a view hands over the whole array it views, so its other views are kept too.

    Refused with a `ValueError`, because someone could still write the memory under a message: a
    writeable view (its memory belongs to another array or buffer; freeze it with
    ``array.setflags(write=False)`` once nothing writes it), and a view of a writeable array.
    Memory behind a non-numpy buffer (bytes, a ctypes pointer, an Arrow buffer) is your promise:
    it must not change while a message holds it.

    WHY public (like_keras v0 contract §2.3, 2026-11-15): `frozen_array` copies every array this
    library did not freeze itself, so without `adopt` every receive across a process copies.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError(
            f"adopt takes a numpy array, got {type(array).__name__} (frozen_array copies anything)"
        )
    if array.flags.writeable and not array.flags.owndata:
        raise ValueError(
            "adopt refuses a writeable view: its memory belongs to another array or buffer that "
            "can still write it; call array.setflags(write=False) once nothing does, or pass a copy"
        )
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
        if root.flags.writeable:
            raise ValueError(
                "adopt refuses a view of a writeable array: its owner can still write the memory; "
                "freeze the owner (owner.setflags(write=False)) or pass a copy"
            )
    # WHY own the root, not `array`: numpy collapses a view's base to the array holding the memory,
    # so a row of an adopted (N, J) reshape points at the flat buffer, never at the reshape.
    freeze_new(root)
    return array


def freeze_new(array: np.ndarray) -> np.ndarray:
    """Freeze and own an array this library just made (or a view of a temporary only it holds),
    without copying or checking. Internal use only; callers outside go through `adopt`."""
    array.setflags(False)  # WHY positional: half the cost of write=False (keyword parsing)
    _OWNED[id(array)] = _weak(array)
    if len(_OWNED) > _owned_sweep_at:
        _sweep_owned()
    return array


def _is_owned(array: np.ndarray) -> bool:
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    ref = _OWNED.get(id(root))
    return ref is not None and ref() is root


def _sweep_owned() -> None:
    """Drop the entries of arrays that no longer exist; run when the registry doubles."""
    global _owned_sweep_at
    for key, ref in list(_OWNED.items()):
        if ref() is None and _OWNED.get(key) is ref:
            _OWNED.pop(key, None)
    _owned_sweep_at = max(_OWNED_SWEEP_FLOOR, 2 * len(_OWNED))


def optional_array(value: Any, dtype: Any = np.float64) -> np.ndarray | None:
    return None if value is None else frozen_array(value, dtype)


class FrozenDict(Mapping):
    """A read-only dict for mapping-valued fields (`channels`).

    WHY not `types.MappingProxyType`: a proxy can't be pickled, so messages holding one could
    not cross a process boundary (multiprocessing, ray) or be deep-copied.
    """

    __slots__ = ("_data",)

    def __init__(self, data: Any = ()) -> None:
        self._data = dict(data)

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenDict({self._data!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (FrozenDict, (self._data,))


def set_field(msg: Msg, name: str, value: Any) -> None:
    """Normalise a field inside `__post_init__` of a frozen dataclass."""
    object.__setattr__(msg, name, value)


class Msg:
    """Base of every message. Subclasses are `@dataclass(frozen=True, eq=False, repr=False)`.

    The base supplies array-aware `==` and `hash`, a compact `repr` that never dumps a large
    array, `replace()`, and a lossless `to_dict()` / `from_dict()`.
    """

    __slots__ = ()

    type_name: ClassVar[str]
    """Stable name like ``"trajectory/JointTrajectory"``, stored in serialised dicts."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        module = cls.__module__.split(".")
        domain = module[1] if module[0] == "robot_msgs" and len(module) > 2 else cls.__module__
        cls.type_name = f"{domain}/{cls.__name__}"
        _REGISTRY[cls.type_name] = cls

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(
            values_equal(getattr(self, f.name), getattr(other, f.name))
            for f in dataclasses.fields(self)  # type: ignore[arg-type]
        )

    def __hash__(self) -> int:
        fields = dataclasses.fields(self)  # type: ignore[arg-type]
        return hash((type(self), *(_hashable(getattr(self, f.name)) for f in fields)))

    def __repr__(self) -> str:
        parts = []
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            if not f.repr:
                continue
            value = getattr(self, f.name)
            if _is_unset(value, f):
                continue
            parts.append(f"{f.name}={short_repr(value)}")
        return f"{type(self).__name__}({', '.join(parts)})"

    def replace(self: M, **changes: Any) -> M:
        """A copy with some fields changed. Validation runs again."""
        return dataclasses.replace(self, **changes)  # type: ignore[type-var]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict with a ``"_type"`` key; arrays keep their dtype and shape."""
        return to_dict(self)

    @classmethod
    def from_dict(cls: type[M], data: Mapping[str, Any], *, unknown: str | None = None) -> M:
        """Decode `to_dict`'s output. A key that is not a field raises `UnknownFieldsError`
        unless ``unknown="drop"`` or ``"keep"`` (see `robot_msgs.from_dict`)."""
        return from_dict(data, cls, unknown=unknown)

    # WHY methods (Zach, 2026-11-26: "I like how simple and clear it is to read"):
    # ``state.save("arm")`` / ``state = RobotState.load("arm")``. Rules in robot_msgs._storage.

    def save(self, path: Any) -> Any:
        """Save this message to `path`, atomically; returns the `Path` written.

        ``.json`` is human-readable, ``.npz`` compact (arrays raw, no pickle); any other name gets
        ``.npz`` appended, as `numpy.savez` does. Many messages at once: `robot_msgs.save`.
        """
        from robot_msgs._storage import save

        return save(self, path)

    @classmethod
    def load(cls: type[M], path: Any, *, unknown: str | None = None) -> M:
        """The message saved at `path` (same suffix rule as `save`).

        ``JointState.load(p)`` raises `TypeError` when the file holds another type;
        ``Msg.load(p)`` returns whatever type the file names. A stored key that is not a field
        raises `UnknownFieldsError` unless ``unknown="drop"`` or ``"keep"``.
        """
        from robot_msgs._storage import load_message

        return load_message(cls, path, unknown=unknown)  # type: ignore[return-value]

    # WHY methods on the base (Zach, 2026-11-11): "type.show() and a visualisation just shows up".
    # Both import lazily, so the core stays numpy-only; the work lives in robot_msgs.viz.

    def show(self, name: str | None = None, *, viewer: str = "rerun", **options: Any) -> Any:
        """Open this message in a viewer: ``"rerun"`` (default, 2-D + 3-D), ``"viser"`` (3-D) or
        ``"matplotlib"``; `robot_msgs.viewers` lists them and how to add one. ``options`` go to the
        viewer: ``traj.show(robot="ur5e.urdf", tool=tcp)`` draws a JointTrajectory as its URDF arm.

        To overlay several, use ``robot_msgs.viz.rerun.show(target=a, real=b)``.
        """
        from robot_msgs import viewers

        return viewers.get(viewer).show(self, name, **options)

    def plot(self, **options: Any) -> Any:
        """This message as a matplotlib figure, for reports and notebooks (``robot-msgs[viz]``)."""
        from robot_msgs.viz import plot

        return plot(self, **options)


# ── equality, hashing, repr ──────────────────────────────────────────────────


def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return False
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return bool(a == b)


def _hashable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "fc":
            value = value + 0.0  # -0.0 → 0.0 so equal arrays hash equally
            value = np.where(np.isnan(value), np.nan, value)
        return (value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, Mapping):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return value


def _is_unset(value: Any, f: dataclasses.Field) -> bool:
    if value is None:
        return True
    if isinstance(value, (Mapping, tuple)) and not value:
        return True
    if isinstance(value, Msg) and f.default is not dataclasses.MISSING:
        return value == f.default
    if (
        isinstance(value, Msg) and f.default_factory is not dataclasses.MISSING  # type: ignore[misc]
    ):
        return value == f.default_factory()  # type: ignore[misc]
    return False


def short_repr(value: Any) -> str:
    """repr that summarises big arrays as ``float64[500×6]`` instead of printing them."""
    if isinstance(value, np.ndarray):
        if value.size <= 8:
            return np.array2string(value, precision=4, separator=", ", suppress_small=True)
        return f"{value.dtype}[{'×'.join(str(n) for n in value.shape)}]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{k!r}: {short_repr(v)}" for k, v in value.items()) + "}"
    if isinstance(value, tuple) and len(value) > 6:
        head = ", ".join(short_repr(v) for v in value[:3])
        return f"({head}, … {len(value) - 3} more)"
    if isinstance(value, float):
        # WHY repr, not a rounded format: a stamp like 1761600000.25 must print as itself.
        return repr(value)
    return repr(value)


def time_tolerance(magnitude: float) -> float:
    """How far apart two instants on one clock can be and still be the same instant, in seconds.

    One nanosecond (ROS time's resolution), or 8 float64 steps at `magnitude` (the largest |t| on
    that clock) when those are coarser: 1.9e-6 s at an epoch stamp of 1.76e9 s.
    WHY not ``1e-9 * |t|`` (the rule until 2026-11-24): relative to the clock's origin, it is 1.76 s
    at an epoch stamp, so `check` began the goal phase 1.76 s early and passed a path breach.
    """
    return max(1e-9, 8.0 * float(np.spacing(abs(float(magnitude)))))


def allclose(a: Any, b: Any, *, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """Structural approximate equality for messages (same types, numbers within tolerance)."""
    if isinstance(a, Msg) or isinstance(b, Msg):
        if type(a) is not type(b):
            return False
        return all(
            allclose(getattr(a, f.name), getattr(b, f.name), rtol=rtol, atol=atol)
            for f in dataclasses.fields(a)  # type: ignore[arg-type]
        )
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind in "fciu" and b.dtype.kind in "fciu":
            return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
        return bool(np.array_equal(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol) or (math.isnan(a) and math.isnan(b))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(allclose(a[k], b[k], rtol=rtol, atol=atol) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            allclose(x, y, rtol=rtol, atol=atol) for x, y in zip(a, b, strict=True)
        )
    return values_equal(a, b)


# ── dict / JSON / npz round-trips ────────────────────────────────────────────


def to_dict(msg: Msg, *, arrays: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Encode a message as plain dicts and lists.

    With `arrays`, array payloads go into that dict (for `save_npz`) and the encoded tree only
    keeps a reference to them.
    """
    out: dict[str, Any] = {"_type": msg.type_name}
    for f in dataclasses.fields(msg):  # type: ignore[arg-type]
        out[f.name] = _encode(getattr(msg, f.name), arrays)
    # WHY re-emit what `unknown="keep"` held (protobuf's unknown-field rule): an older reader that
    # loads a newer file and saves it again must not lose the fields it does not know.
    for key, value in unknown_fields(msg).items():
        out.setdefault(key, _encode(value, arrays))
    return out


def _encode(value: Any, arrays: dict[str, np.ndarray] | None) -> Any:
    if isinstance(value, Msg):
        return to_dict(value, arrays=arrays)
    if isinstance(value, np.ndarray):
        if arrays is not None:
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"npz": key}
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "data": value.ravel().tolist(),
        }
    if isinstance(value, Mapping):
        return {str(k): _encode(v, arrays) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_encode(v, arrays) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, enum.Enum):
        # WHY (0.16): IKFailure / PlanFailure are str enums; the wire carries their plain value
        return value.value
    if isinstance(value, Value):
        # WHY: the wire carries numbers; ranges and sources stay in Python (space.plain).
        return value.value
    return value


# ── unknown keys ─────────────────────────────────────────────────────────────
#
# WHY refuse by default (Zach: "render stored properties truthfully, never silently normalise or
# drop"; vault "Versioned Deployments ... 5 Proposals (2026-11-29)", P5): `from_dict` used to skip
# any key that was not a field, so a renamed or misspelt key in an Episode, a recording or a JSON
# config vanished and its field read the default, with no error. Now the reader says what it wants:
#
# - ``"error"`` (default): raise `UnknownFieldsError`, naming the keys, the type and its fields.
# - ``"drop"``: the old behaviour, on purpose (a reader that knowingly reads a newer writer).
# - ``"keep"``: decode the known fields and hold the rest on the message, outside its dataclass
#   fields: `unknown_fields(msg)` shows them and `to_dict` writes them back, so load-then-save
#   keeps them. They take no part in ``==``, ``hash`` or validation, and `replace()` makes a new
#   message without them. WHY not a ``_extra`` field on every type: a field would change every
#   type's signature, repr, equality and wire layout for data the type does not define.

UNKNOWN_POLICIES = ("error", "drop", "keep")
_UNKNOWN_ATTR = "_robot_msgs_unknown_fields"
# WHY a context variable: messages decoded inside a constructor (`Tolerances` groups,
# `Condition.record`) call `from_dict` from `__post_init__`, which has no `unknown=` argument; they
# follow the outermost call's policy.
_unknown_policy: ContextVar[str] = ContextVar("robot_msgs_unknown_policy", default="error")


class UnknownFieldsError(ValueError):
    """Stored data holds keys that are not fields of the type it names.

    A `ValueError`, so code that already caught a bad decode still does.
    """

    def __init__(
        self, type_name: str, keys: tuple[str, ...], known: tuple[str, ...], where: str = ""
    ) -> None:
        self.type_name = type_name
        self.keys = keys
        self.known = known
        self.where = where
        super().__init__(type_name, keys, known, where)

    def at(self, field_name: str) -> UnknownFieldsError:
        """The same error, located one field further out."""
        where = f"{field_name}.{self.where}" if self.where else field_name
        return UnknownFieldsError(self.type_name, self.keys, self.known, where)

    def __str__(self) -> str:
        place = f" at {self.where!r}" if self.where else ""
        return (
            f"{self.type_name}{place} has no field {', '.join(map(repr, self.keys))}; its fields "
            f"are {', '.join(self.known)}. A renamed or misspelt key would read as the default, so "
            "it is refused: rename it, or pass unknown='keep' (hold it, inspect with "
            "robot_msgs.unknown_fields) or unknown='drop' (ignore it)."
        )


def _check_policy(unknown: str) -> str:
    if unknown not in UNKNOWN_POLICIES:
        raise ValueError(f"unknown= takes one of {UNKNOWN_POLICIES}, got {unknown!r}")
    return unknown


@contextmanager
def unknown_policy(unknown: str) -> Iterator[None]:
    """Decode with this ``unknown=`` policy inside the block, for readers several calls away from
    `from_dict` (a library's own loader). An explicit ``unknown=`` argument still wins."""
    token = _unknown_policy.set(_check_policy(unknown))
    try:
        yield
    finally:
        _unknown_policy.reset(token)


def unknown_fields(msg: Msg) -> Mapping[str, Any]:
    """The keys `from_dict(..., unknown="keep")` found beside `msg`'s fields; empty otherwise."""
    return getattr(msg, _UNKNOWN_ATTR, None) or FrozenDict()


def from_dict(
    data: Mapping[str, Any],
    cls: type[M] | None = None,
    *,
    arrays: Mapping[str, np.ndarray] | None = None,
    unknown: str | None = None,
) -> M:
    """Decode what `to_dict` produced. `cls` defaults to the class named by ``"_type"``.

    A key that is not a field of the type raises `UnknownFieldsError`, at any depth; ``unknown=``
    ``"drop"`` ignores such keys and ``"keep"`` holds them (`unknown_fields`). Default: the
    enclosing `unknown_policy`, else ``"error"``.
    """
    if unknown is None:
        return _from_dict(data, cls, arrays)
    with unknown_policy(unknown):
        return _from_dict(data, cls, arrays)


def _from_dict(
    data: Mapping[str, Any], cls: type[M] | None, arrays: Mapping[str, np.ndarray] | None
) -> M:
    target = (resolve_type(data["_type"]) or _REGISTRY[data["_type"]]) if "_type" in data else cls
    if target is None:
        raise ValueError("from_dict needs a class or a '_type' key")
    if cls is not None and not issubclass(target, cls):
        raise TypeError(f"{data.get('_type')} is not a {cls.__name__}")
    fields = dataclasses.fields(target)  # type: ignore[arg-type]
    known = {f.name for f in fields}
    # WHY "_type" is not an unknown key: it is the envelope, written by every `to_dict`.
    extra = [key for key in data if key != "_type" and key not in known]
    policy = _unknown_policy.get()
    if extra and policy == "error":
        raise UnknownFieldsError(
            target.type_name, tuple(map(str, extra)), tuple(f.name for f in fields)
        )
    hints = typing.get_type_hints(target)
    kwargs = {}
    for f in fields:
        # WHY a non-init field is skipped, not refused: `to_dict` writes every field, and one the
        # constructor derives is recomputed from the others.
        if f.init and f.name in data:
            try:
                kwargs[f.name] = _decode(data[f.name], hints[f.name], arrays)
            except UnknownFieldsError as error:
                raise error.at(f.name) from None
    msg = target(**kwargs)
    if extra and policy == "keep":
        held = FrozenDict({key: _decode(data[key], Any, arrays) for key in extra})
        object.__setattr__(msg, _UNKNOWN_ATTR, held)
    return msg  # type: ignore[return-value]


def _decode(value: Any, hint: Any, arrays: Mapping[str, np.ndarray] | None) -> Any:
    if value is None:
        return None
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return _decode(value, options[0], arrays)
        # WHY: a union of messages (JointCommandStep.done_when) is told apart by its "_type" key.
        if isinstance(value, Mapping) and "_type" in value:
            return from_dict(value, arrays=arrays)
        return value
    if hint is np.ndarray or origin is np.ndarray:
        return _decode_array(value, arrays)
    if isinstance(hint, type) and issubclass(hint, Msg):
        return from_dict(value, hint, arrays=arrays)
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode(v, args[0], arrays) for v in value)
        return tuple(_decode(v, a, arrays) for v, a in zip(value, args, strict=True))
    if origin in (dict, Mapping) or origin is getattr(typing, "Mapping", None):
        value_hint = args[1] if len(args) == 2 else Any
        return {k: _decode(v, value_hint, arrays) for k, v in value.items()}
    if hint is Any and isinstance(value, Mapping) and ("npz" in value or "dtype" in value):
        return _decode_array(value, arrays)
    # WHY: a field typed Any that holds messages (JointCommandSequence.steps: steps or primitives, 0.8)
    # decodes each by its "_type" key, as a union does
    if hint is Any and isinstance(value, Mapping) and "_type" in value:
        return from_dict(value, arrays=arrays)
    return value


def _decode_array(value: Mapping[str, Any], arrays: Mapping[str, np.ndarray] | None) -> np.ndarray:
    if "npz" in value:
        if arrays is None:
            raise ValueError("array reference without an npz archive")
        return frozen_array(arrays[value["npz"]], None)
    array = np.array(value["data"], dtype=np.dtype(value["dtype"])).reshape(value["shape"])
    return freeze_new(array)


def save_npz(msg: Msg, path: Any) -> None:
    """Save a message compactly: arrays as raw npz entries, everything else as JSON."""
    arrays: dict[str, np.ndarray] = {}
    tree = to_dict(msg, arrays=arrays)
    np.savez(path, __msg__=np.array(json.dumps(tree)), **arrays)


def load_npz(path: Any, *, unknown: str | None = None) -> Msg:
    with np.load(path, allow_pickle=False) as archive:
        tree = json.loads(str(archive["__msg__"]))
        arrays = {k: archive[k] for k in archive.files if k != "__msg__"}
    return from_dict(tree, arrays=arrays, unknown=unknown)


def message_types() -> dict[str, type[Msg]]:
    """Every registered message type by its `type_name`."""
    return dict(_REGISTRY)
