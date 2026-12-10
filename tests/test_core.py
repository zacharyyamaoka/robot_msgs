"""The Msg base: read-only arrays, value equality, compact repr, lossless round-trips."""

from dataclasses import dataclass, field

import numpy as np
import pytest

import robot_msgs
from robot_msgs._core import (
    Array,
    Msg,
    adopt,
    allclose,
    frozen_array,
    load_npz,
    message_types,
    optional_array,
    save_npz,
    set_field,
)
from robot_msgs.control import ServoState
from robot_msgs.std import Header


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class Sample(Msg):
    values: Array
    labels: tuple[str, ...] = ()
    extra: Array | None = None
    header: Header = field(default_factory=Header)

    def __post_init__(self) -> None:
        set_field(self, "values", frozen_array(self.values))
        set_field(self, "extra", optional_array(self.extra))
        set_field(self, "labels", tuple(self.labels))


def test_construction_copies_and_freezes_the_callers_array():
    mine = np.arange(4.0)
    msg = Sample(values=mine)
    mine[0] = 99.0
    assert msg.values[0] == 0.0
    with pytest.raises(ValueError):
        msg.values[0] = 1.0


def test_views_of_frozen_arrays_are_not_copied_again():
    msg = Sample(values=np.arange(10.0))
    view = msg.values[2:5]
    assert frozen_array(view) is view
    assert np.shares_memory(Sample(values=view).values, msg.values)


def test_a_callers_read_only_array_is_still_copied():
    theirs = np.arange(3.0)
    theirs.setflags(write=False)
    msg = Sample(values=theirs)
    assert not np.shares_memory(msg.values, theirs)  # they could flip it writeable again


# ── the ownership registry (0.33: callback-free weak references, swept when it doubles) ──────


def test_a_stale_registry_entry_never_vouches_for_a_new_array_at_the_same_id():
    import gc
    import weakref

    from robot_msgs import _core

    theirs = np.arange(3.0)
    theirs.setflags(write=False)
    gone = frozen_array([1.0, 2.0])
    dead = weakref.ref(gone)
    del gone
    gc.collect()
    assert dead() is None
    other = frozen_array([5.0])
    try:
        # what a reused id looks like: the entry under `theirs`'s id points elsewhere or at nothing
        for stale in (dead, weakref.ref(other)):
            _core._OWNED[id(theirs)] = stale
            assert not _core._is_owned(theirs)
            assert not np.shares_memory(Sample(values=theirs).values, theirs)
    finally:
        _core._OWNED.pop(id(theirs), None)


def test_the_registry_is_swept_and_keeps_every_live_array_owned():
    from robot_msgs import _core

    keep = Sample(values=np.arange(10.0))
    batch = [Sample(values=[float(i)]) for i in range(2 * _core._OWNED_SWEEP_FLOOR)]
    assert len(_core._OWNED) <= _core._owned_sweep_at  # inserting past the mark swept
    held = len(_core._OWNED)
    del batch
    _core._sweep_owned()
    assert len(_core._OWNED) < held - _core._OWNED_SWEEP_FLOOR  # the dead entries are gone
    view = keep.values[2:5]
    assert frozen_array(view) is view


# ── robot_msgs.adopt: the public no-copy door ────────────────────────────────


def test_adopt_keeps_a_read_only_buffer_view_and_its_views_without_a_copy():
    # What a transport hands over on receive: read-only numpy views over bytes it did not allocate,
    # a flat column reshaped to (samples, joints). like_keras v0 contract §7.3.
    frame = np.arange(6.0).tobytes()
    column = np.frombuffer(frame, dtype=np.float64)
    rows = column.reshape(2, 3)
    assert robot_msgs.adopt(rows) is rows
    row = rows[1]  # numpy makes its base the flat column, not `rows`
    assert frozen_array(rows) is rows and frozen_array(row) is row
    assert Sample(values=rows).values is rows
    state = ServoState(name=("j1", "j2", "j3"), position=rows[1])
    assert np.shares_memory(state.position, column) and state.position.tolist() == [3.0, 4.0, 5.0]


def test_adopt_freezes_a_writeable_array_that_owns_its_memory_in_place():
    fresh = np.arange(3.0)
    assert robot_msgs.adopt(fresh) is fresh
    assert not fresh.flags.writeable
    assert Sample(values=fresh).values is fresh


def test_adopt_refuses_memory_someone_can_still_write():
    owner = np.arange(4.0)
    writeable_view = owner[:2]
    with pytest.raises(ValueError, match="refuses a writeable view"):
        robot_msgs.adopt(writeable_view)
    read_only_view = owner[:2]
    read_only_view.setflags(write=False)
    with pytest.raises(ValueError, match="refuses a view of a writeable array"):
        robot_msgs.adopt(read_only_view)
    assert owner.flags.writeable and writeable_view.flags.writeable  # never touched
    assert not np.shares_memory(Sample(values=read_only_view).values, owner)  # still copied
    with pytest.raises(TypeError, match="adopt takes a numpy array"):
        robot_msgs.adopt([1.0, 2.0])


def test_adopt_is_public():
    assert "adopt" in robot_msgs.__all__ and robot_msgs.adopt is adopt


def test_equality_and_hash_are_by_value():
    a = Sample(values=[1.0, 2.0], labels=("x",))
    b = Sample(values=np.array([1.0, 2.0]), labels=["x"])
    assert a == b and hash(a) == hash(b)
    assert a != Sample(values=[1.0, 2.5], labels=("x",))
    assert Sample(values=[np.nan, -0.0]) == Sample(values=[np.nan, 0.0])
    assert hash(Sample(values=[np.nan, -0.0])) == hash(Sample(values=[np.nan, 0.0]))


def test_repr_summarises_big_arrays_and_skips_unset_fields():
    assert repr(Sample(values=np.zeros((500, 6)))) == "Sample(values=float64[500×6])"
    assert "header" not in repr(Sample(values=[1.0]))
    assert "frame_id='map'" in repr(Sample(values=[1.0], header=Header(frame_id="map")))


def test_replace_revalidates_and_never_mutates():
    a = Sample(values=[1.0])
    b = a.replace(values=[2.0, 3.0])
    assert a.values.tolist() == [1.0] and b.values.tolist() == [2.0, 3.0]


def test_dict_round_trip_is_lossless_and_names_the_type():
    msg = Sample(values=np.ones((2, 3)), labels=("a", "b"), header=Header(1.5, "world"))
    data = msg.to_dict()
    assert data["_type"] == "test_core/Sample"
    assert Msg.from_dict.__func__(Sample, data) == msg
    assert Sample.from_dict(data) == msg


def test_npz_round_trip(tmp_path):
    msg = Sample(values=np.random.default_rng(0).normal(size=(50, 7)), extra=[1, 2])
    save_npz(msg, tmp_path / "m.npz")
    assert load_npz(tmp_path / "m.npz") == msg


def test_allclose_tolerates_float_noise_only():
    a = Sample(values=[1.0, 2.0])
    assert allclose(a, Sample(values=[1.0 + 1e-13, 2.0]))
    assert not allclose(a, Sample(values=[1.1, 2.0]))


def test_header_time_helpers():
    h = Header.from_sec_nanosec(1_700_000_000, 123_456_789, "base")
    sec, nanosec = h.to_sec_nanosec()
    assert sec == 1_700_000_000 and abs(nanosec - 123_456_789) < 500
    assert abs(h.stamp_ns - 1_700_000_000_123_456_789) < 500  # float64 keeps ~0.24 µs here
    with pytest.raises(ValueError):
        Header(stamp=float("nan"))


def test_nanosecond_conversions_are_exact_where_the_float_is():
    """Regression: these went through stamp * 1e9 and lost up to 256 ns at today's epoch."""
    assert Header(1761600000.25).to_sec_nanosec() == (1761600000, 250_000_000)
    assert Header(1761600000.25).stamp_ns == 1_761_600_000_250_000_000
    assert Header.from_ns(1_761_600_000_250_000_000).stamp == 1761600000.25
    assert Header(-1.5).to_sec_nanosec() == (-2, 500_000_000)
    for stamp in (0.0, 1e-9, 12.000000001, 1761600000.999999):
        sec, nanosec = Header(stamp).to_sec_nanosec()
        assert 0 <= nanosec < 1_000_000_000
        assert Header.from_sec_nanosec(sec, nanosec).stamp == stamp


def test_types_register_under_domain_names():
    assert message_types()["std/Header"] is Header
