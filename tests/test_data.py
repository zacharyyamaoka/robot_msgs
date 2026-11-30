"""robot_msgs.data: what to record, keep and offload, as intent with no backend behind it.

Written from the brief (Zach, Daily Note 2026-11-30: "I want to have implementation independent
classes/domains types etc, so we can describe the intent") and the vault note "The Outside View —
Data Flow, the Company Black Box and the Top Level (2026-11-30)" §2.4. `select_windows` is the
proof the intent is executable: events + a policy in, the windows to keep out.
"""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

import robot_msgs
from robot_msgs.data import (
    WHEN_FULL,
    Channel,
    Event,
    Fidelity,
    RecordingPolicy,
    RecordingRef,
    Replication,
    Retention,
    Trigger,
    Window,
    select_windows,
)

DAY = 86_400.0
T0 = 1_761_609_600.0  # 2025-10-28 00:00:00 UTC: a day boundary on the epoch clock
assert T0 % DAY == 0.0


def policy(*triggers: Trigger) -> RecordingPolicy:
    return RecordingPolicy(
        channels=(Channel(name="/camera/color", schema="sensor/Image"),),
        always=Fidelity(rate_hz=2.0, image_rate_hz=0.2, compression="zstd"),
        ring=Retention(max_bytes=1_000_000_000, max_age_s=300.0, when_full="fifo"),
        triggers=triggers,
    )


def trigger(id="fail", before=5.0, after=2.0, budget=10) -> Trigger:
    return Trigger(id=id, when=f"{id} fired", window=Window(before_s=before, after_s=after),
                   budget_per_day=budget)  # fmt: skip


def event(t: float, id="fail", end: float | None = None) -> Event:
    return Event(trigger_id=id, start=T0 + t, end=T0 + (t if end is None else end))


def spans(refs) -> list[tuple[float, float]]:
    return [(ref.start - T0, ref.end - T0) for ref in refs]


# ── the types construct, are frozen, and are registered ─────────────────────


def test_every_type_constructs_with_its_fields():
    window = Window(before_s=5.0, after_s=2.0)
    assert (window.before_s, window.after_s) == (5.0, 2.0)
    assert Channel(name="/joints", schema="sensor/JointState").schema == "sensor/JointState"
    fidelity = Fidelity(rate_hz=2.0, image_rate_hz=0.2, compression="zstd")
    assert (fidelity.rate_hz, fidelity.image_rate_hz, fidelity.compression) == (2.0, 0.2, "zstd")
    ring = Retention(max_bytes=10, max_age_s=None, when_full="refuse")
    assert (ring.max_bytes, ring.max_age_s, ring.when_full) == (10, None, "refuse")
    assert Retention(max_bytes=10).when_full == "fifo" and Retention(max_bytes=10).max_age_s is None
    fail = trigger()
    assert (fail.id, fail.when, fail.window, fail.budget_per_day) == ("fail", "fail fired", window,
                                                                      10)  # fmt: skip
    seen = Event(trigger_id="fail", start=1.0, end=2.0, labels=(("item", "vial"),))
    assert seen.labels == (("item", "vial"),)
    ref = RecordingRef(store="cell_edge", key="k", start=1.0, end=2.0)
    assert (ref.store, ref.key, ref.start, ref.end, ref.duration_s) == ("cell_edge", "k", 1.0, 2.0,
                                                                         1.0)  # fmt: skip
    offload = Replication(source="edge", dest="office", filter="", priority=2, max_bytes_per_s=10)
    assert (offload.source, offload.dest, offload.priority) == ("edge", "office", 2)
    whole = policy(fail).replace(offload=(offload,))
    assert whole.triggers == (fail,) and whole.offload == (offload,)
    assert WHEN_FULL == ("fifo", "refuse")


def test_event_labels_take_a_mapping_and_keep_pairs_of_strings():
    assert Event(trigger_id="fail", start=0.0, end=0.0, labels={"item": "vial"}).labels == (
        ("item", "vial"),
    )
    assert Event(trigger_id="fail", start=0.0, end=0.0).labels == ()


def test_the_types_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Window(before_s=1.0, after_s=1.0).before_s = 2.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy().triggers = ()  # type: ignore[misc]


def test_every_type_is_registered_under_data():
    names = {"Channel", "Fidelity", "Retention", "Window", "Trigger", "Event", "RecordingRef",
             "Replication", "RecordingPolicy"}  # fmt: skip
    registry = robot_msgs.message_types()
    for name in names:
        cls = getattr(robot_msgs.data, name)
        assert cls.type_name == f"data/{name}"
        assert registry[f"data/{name}"] is cls


def test_a_policy_and_its_events_round_trip_through_json(tmp_path):
    whole = policy(trigger(), trigger("noise", 10.0, 10.0, 2)).replace(
        offload=(Replication(source="edge", dest="office", filter="trigger_id == 'fail'",
                             priority=1, max_bytes_per_s=2_000_000),),
    )  # fmt: skip
    stream = [whole, event(100.0), Event(trigger_id="fail", start=1.0, end=1.5,
                                         labels={"item": "vial", "cell": "pilot"}),
              RecordingRef(store="edge", key="window/1", start=0.0, end=7.0)]  # fmt: skip
    decoded = [robot_msgs.from_dict(json.loads(json.dumps(msg.to_dict()))) for msg in stream]
    assert decoded == stream and [type(m) for m in decoded] == [type(m) for m in stream]
    assert whole.to_dict()["_type"] == "data/RecordingPolicy"
    whole.save(tmp_path / "policy.json")
    assert RecordingPolicy.load(tmp_path / "policy.json") == whole
    assert robot_msgs.data.RecordingPolicy.load(tmp_path / "policy.json").ring.max_age_s == 300.0


# ── validation refuses bad values, by field name ────────────────────────────


@pytest.mark.parametrize(
    ("build", "error", "name"),
    [
        (lambda: Window(before_s=-1.0, after_s=0.0), ValueError, "before_s"),
        (lambda: Window(before_s=0.0, after_s=-0.5), ValueError, "after_s"),
        (lambda: Window(before_s=math.nan, after_s=0.0), ValueError, "before_s"),
        (lambda: Window(before_s=0.0, after_s=math.inf), ValueError, "after_s"),
        (lambda: Channel(name="", schema="sensor/Image"), ValueError, "name"),
        (lambda: Channel(name="/c", schema=" "), ValueError, "schema"),
        (lambda: Fidelity(rate_hz=-1.0, image_rate_hz=0.2), ValueError, "rate_hz"),
        (lambda: Fidelity(rate_hz=1.0, image_rate_hz=-0.2), ValueError, "image_rate_hz"),
        (lambda: Fidelity(rate_hz=math.inf, image_rate_hz=0.2), ValueError, "rate_hz"),
        (lambda: Fidelity(rate_hz=1.0, image_rate_hz=0.2, compression=""), ValueError,
         "compression"),
        (lambda: Retention(max_bytes=0), ValueError, "max_bytes"),
        (lambda: Retention(max_bytes=-5), ValueError, "max_bytes"),
        (lambda: Retention(max_bytes=1.5), TypeError, "max_bytes"),
        (lambda: Retention(max_bytes=True), TypeError, "max_bytes"),
        (lambda: Retention(max_bytes=10, max_age_s=0.0), ValueError, "max_age_s"),
        (lambda: Retention(max_bytes=10, max_age_s=math.nan), ValueError, "max_age_s"),
        (lambda: Retention(max_bytes=10, when_full="lifo"), ValueError, "when_full"),
        (lambda: trigger(id=""), ValueError, "id"),
        (lambda: Trigger(id="t", when="", window=Window(before_s=1.0, after_s=1.0),
                         budget_per_day=1), ValueError, "when"),
        (lambda: Trigger(id="t", when="x", window=(1.0, 1.0), budget_per_day=1), TypeError,
         "window"),
        (lambda: trigger(budget=-1), ValueError, "budget_per_day"),
        (lambda: trigger(budget=2.5), TypeError, "budget_per_day"),
        (lambda: Event(trigger_id="", start=0.0, end=0.0), ValueError, "trigger_id"),
        (lambda: Event(trigger_id="t", start=2.0, end=1.0), ValueError, "end"),
        (lambda: Event(trigger_id="t", start=math.nan, end=1.0), ValueError, "start"),
        (lambda: Event(trigger_id="t", start=0.0, end=0.0, labels=(("a",),)), ValueError,
         "labels"),
        (lambda: Event(trigger_id="t", start=0.0, end=0.0, labels="item=vial"), TypeError,
         "labels"),
        (lambda: RecordingRef(store="", key="k", start=0.0, end=1.0), ValueError, "store"),
        (lambda: RecordingRef(store="s", key="", start=0.0, end=1.0), ValueError, "key"),
        (lambda: RecordingRef(store="s", key="k", start=1.0, end=0.0), ValueError, "end"),
        (lambda: Replication(source="", dest="d", max_bytes_per_s=1), ValueError, "source"),
        (lambda: Replication(source="s", dest="", max_bytes_per_s=1), ValueError, "dest"),
        (lambda: Replication(source="s", dest="s", max_bytes_per_s=1), ValueError, "dest"),
        (lambda: Replication(source="s", dest="d", max_bytes_per_s=0), ValueError,
         "max_bytes_per_s"),
        (lambda: Replication(source="s", dest="d", max_bytes_per_s=1, priority=1.5), TypeError,
         "priority"),
        (lambda: policy().replace(always=2.0), TypeError, "always"),
        (lambda: policy().replace(ring=None), TypeError, "ring"),
        (lambda: policy().replace(channels=(Channel(name="/c", schema="a"),
                                            Channel(name="/c", schema="b"))), ValueError,
         "channels"),
        (lambda: policy(trigger("t"), trigger("t")), ValueError, "triggers"),
        (lambda: policy().replace(channels=("/c",)), TypeError, "channels"),
        (lambda: policy().replace(offload=(Window(before_s=0.0, after_s=0.0),)), TypeError,
         "offload"),
    ],
)  # fmt: skip
def test_bad_values_are_refused_by_name(build, error, name):
    with pytest.raises(error, match=name):
        build()


def test_policy_looks_triggers_up_by_id():
    fail, noise = trigger("fail"), trigger("noise")
    assert policy(fail, noise).trigger("noise") is noise
    with pytest.raises(KeyError, match="missing"):
        policy(fail).trigger("missing")


# ── select_windows: the intent runs ─────────────────────────────────────────


def test_no_events_keep_nothing():
    assert select_windows((), policy(trigger())) == ()


def test_each_event_keeps_its_window_before_and_after():
    refs = select_windows([event(100.0), event(500.0, end=510.0)], policy(trigger()))
    assert spans(refs) == [(95.0, 102.0), (495.0, 512.0)]
    assert all(isinstance(ref, RecordingRef) and ref.store == "ring" for ref in refs)
    assert len({ref.key for ref in refs}) == 2


def test_overlapping_and_touching_windows_merge():
    refs = select_windows([event(100.0), event(103.0), event(107.0)], policy(trigger()))
    # [95, 102] ∪ [98, 105] ∪ [102, 109]: one window
    assert spans(refs) == [(95.0, 109.0)]


def test_windows_of_different_triggers_merge_too():
    refs = select_windows(
        [event(100.0, "fail"), event(110.0, "noise")],
        policy(trigger("fail"), trigger("noise", before=10.0, after=1.0)),
    )
    assert spans(refs) == [(95.0, 111.0)]


def test_input_order_does_not_matter_and_store_is_named():
    events = [event(t) for t in (900.0, 100.0, 500.0, 103.0)]
    forward = select_windows(events, policy(trigger()), store="cell_edge")
    assert forward == select_windows(events[::-1], policy(trigger()), store="cell_edge")
    assert {ref.store for ref in forward} == {"cell_edge"}
    assert [ref.start for ref in forward] == sorted(ref.start for ref in forward)


def test_budget_keeps_the_first_windows_of_each_day():
    events = [event(t) for t in (1000.0, 2000.0, 3000.0, 4000.0, 5000.0)]
    events += [event(DAY + 1000.0), event(DAY + 2000.0)]
    refs = select_windows(events, policy(trigger(budget=3)))
    assert spans(refs) == [
        (995.0, 1002.0), (1995.0, 2002.0), (2995.0, 3002.0),
        (DAY + 995.0, DAY + 1002.0), (DAY + 1995.0, DAY + 2002.0),
    ]  # fmt: skip


def test_a_burst_inside_one_window_spends_one_budget_unit():
    refs = select_windows([event(100.0), event(101.0), event(102.0), event(900.0)],
                          policy(trigger(budget=1)))  # fmt: skip
    assert spans(refs) == [(95.0, 104.0)]


def test_budget_zero_keeps_nothing_and_unknown_triggers_are_refused_by_id():
    assert select_windows([event(100.0)], policy(trigger(budget=0))) == ()
    with pytest.raises(ValueError, match="ghost"):
        select_windows([event(100.0, "ghost")], policy(trigger()))


def test_hidden_failures_are_all_kept_within_the_budget():
    """Hidden ground truth: failures injected at times the selector never sees as labels.

    Every failure's whole window must be inside one kept window; the noise trigger fires far
    beyond its budget, so the total kept seconds must stay within what the budgets allow.
    """
    rng = np.random.default_rng(20261130)
    days, slot = 3, 1_000.0  # slots 1000 s apart: no window from one slot reaches the next
    fail = trigger("claw_closed_on_nothing", before=5.0, after=2.0, budget=8)
    noise = trigger("hsi_rgb_disagree", before=10.0, after=10.0, budget=2)
    failures, events = [], []
    for day in range(days):
        picked = rng.choice(int(DAY // slot) - 1, size=48, replace=False)
        n_fail = int(rng.integers(1, fail.budget_per_day + 1))
        for index, chosen in enumerate(picked):
            t = day * DAY + chosen * slot + float(rng.uniform(0.0, 500.0))
            if index < n_fail:
                failures.append(t)
                events.append(event(t, fail.id))
            else:
                events.append(event(t, noise.id))
    order = rng.permutation(len(events))
    refs = select_windows([events[i] for i in order], policy(fail, noise))

    kept = spans(refs)
    # WHY on the absolute clock: T0 + t rounds (~1e-8 s at an epoch stamp), so the event's own
    # start, not t, is what the window must cover.
    for t in failures:
        at = T0 + t
        assert any(ref.start <= at - 5.0 and at + 2.0 <= ref.end for ref in refs), t
    allowed = sum(trig.budget_per_day * days * (trig.window.before_s + trig.window.after_s)
                  for trig in (fail, noise))  # fmt: skip
    total = sum(end - start for start, end in kept)
    assert total <= allowed
    # the noise budget is spent, not skipped: two 20 s windows a day besides the failures
    noise_windows = [span for span in kept if math.isclose(span[1] - span[0], 20.0)]
    assert len(noise_windows) == 2 * days
    assert all(a[1] < b[0] for a, b in zip(kept, kept[1:], strict=False))
