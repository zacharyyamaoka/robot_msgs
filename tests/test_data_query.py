"""robot_msgs.data — the frozen outer API of run data (PEP 0001, docs/peps/0001-data-query-and-availability.md).

The ONE selection type (`Query`), what a query returns (`Clip`), where a span is (`Availability`), and the ONE safe
predicate grammar that `Query.where`, `Trigger.when` and `Replication.filter` share. Spec: vault note "Run Data Black
Boxes — Metrics, Options and the Frozen Outer API (2026-11-30)" §5.
"""

from __future__ import annotations

import json

import pytest

import robot_msgs
from robot_msgs.data import (
    AVAILABILITY,
    Availability,
    Clip,
    Event,
    Query,
    Region,
    Replication,
    TimeRange,
    Trigger,
    Window,
    predicate,
)

T0 = 1_764_500_000.0


def roundtrip(msg):
    data = json.loads(json.dumps(msg.to_dict()))
    back = robot_msgs.from_dict(data)
    assert back == msg and type(back) is type(msg)
    return data


# ── the types ────────────────────────────────────────────────────────────────


def test_time_range():
    span = TimeRange(start=T0, end=T0 + 4.0)
    assert span.duration_s == 4.0 and span.contains(T0 + 4.0) and not span.contains(T0 + 4.1)
    assert span.overlaps(TimeRange(T0 + 4.0, T0 + 9.0)) and not span.overlaps(TimeRange(T0 + 5.0, T0 + 9.0))
    with pytest.raises(ValueError):
        TimeRange(start=T0, end=T0 - 1)
    with pytest.raises(ValueError):
        TimeRange(start=float("nan"), end=T0)
    assert roundtrip(span)["_type"] == "data/TimeRange"


def test_region():
    bin_a = Region(frame="cell", center=(0.5, -0.2, 0.0), radius_m=0.1)
    assert bin_a.contains((0.55, -0.2, 0.0)) and not bin_a.contains((0.7, -0.2, 0.0))
    assert bin_a.contains((0.55, -0.2))  # a 2-D point is checked in the plane (fleet_pool's near=(x, y, r))
    with pytest.raises(ValueError):
        Region(frame="cell", center=(0.0, 0.0), radius_m=0.1)  # center is (x, y, z)
    with pytest.raises(ValueError):
        Region(frame="cell", center=(0.0, 0.0, 0.0), radius_m=-1.0)
    with pytest.raises(ValueError):
        Region(frame="", center=(0.0, 0.0, 0.0), radius_m=1.0)
    roundtrip(bin_a)


def test_availability_constants():
    assert AVAILABILITY == ("here", "at_edge", "in_pool", "retired", "unrecorded", "missing")
    assert (Availability.HERE, Availability.AT_EDGE, Availability.IN_POOL) == ("here", "at_edge", "in_pool")
    assert (Availability.RETIRED, Availability.UNRECORDED, Availability.MISSING) == ("retired", "unrecorded", "missing")


def test_event_values_are_additive():
    old = Event(trigger_id="grasp", start=T0, end=T0, labels={"outcome": "fail"})
    assert old.values == ()  # every existing Event still constructs and means the same
    grasp = Event(trigger_id="grasp", start=T0, end=T0, labels={"outcome": "fail"}, values={"force_n": 12.5, "x": 1})
    assert grasp.values == (("force_n", 12.5), ("x", 1.0)) and isinstance(grasp.values[1][1], float)
    with pytest.raises(ValueError):
        Event(trigger_id="grasp", start=T0, end=T0, values={"force_n": float("inf")})
    with pytest.raises((TypeError, ValueError)):
        Event(trigger_id="grasp", start=T0, end=T0, values={"force_n": "high"})
    roundtrip(grasp)
    # a dict written before `values` existed still decodes
    legacy = {"_type": "data/Event", "trigger_id": "grasp", "start": T0, "end": T0, "labels": [["outcome", "fail"]]}
    assert robot_msgs.from_dict(legacy) == old


def test_clip():
    grasp = Event(trigger_id="grasp", start=T0, end=T0, labels={"outcome": "fail"})
    clip = Clip(run_id="20261130T194201Z-pick-a3f9", start=T0 - 2, end=T0 + 2, event=grasp,
                availability="here", gaps=((TimeRange(T0 + 1, T0 + 2), "retired"),))
    assert clip.gaps[0][1] == Availability.RETIRED
    roundtrip(clip)
    roundtrip(Clip(run_id="r", start=T0, end=T0 + 1))  # no event, no gaps, all here
    with pytest.raises(ValueError):
        Clip(run_id="r", start=T0, end=T0 + 1, availability="offsite")  # only the six constants
    with pytest.raises(ValueError):
        Clip(run_id="r", start=T0, end=T0 + 1, gaps=((TimeRange(T0, T0 + 1), "gone"),))
    with pytest.raises(ValueError):
        Clip(run_id="r", start=T0 + 1, end=T0)


def test_query_defaults_and_validation():
    everything = Query()
    assert (everything.event, everything.where, everything.fidelity, everything.sample) == (None, "", "best", 1.0)
    assert everything.pad == Window(before_s=0.0, after_s=0.0) and everything.include == ("streams",)
    failed = Query(event="grasp", where="labels['outcome'] == 'fail'", pad=Window(2.0, 2.0),
                   time=TimeRange(T0, T0 + 3600), robot="bam_arm_1", deployment="cell_7", kind="dev",
                   tags={"suite": "heldout"}, region=Region("cell", (0.5, 0.0, 0.0), 0.2), topics=("/joints/q",),
                   fidelity="full", sample=0.25, seed=7, include=("streams", "media"))
    assert failed.tags == (("suite", "heldout"),)
    roundtrip(failed)
    roundtrip(everything)
    for bad in (dict(fidelity="medium"), dict(sample=1.5), dict(include=("everything",)),
                dict(where="__import__('os').system('rm -rf /')"), dict(where="labels['x'] =="), dict(seed=1.5)):
        with pytest.raises((ValueError, TypeError)):
            Query(**bad)


def test_query_selects_runs_and_events():
    run = {"run_id": "r1", "robot": "bam_arm_1", "deployment": "cell_7", "kind": "dev", "tags": {"suite": "heldout"},
           "started_utc": "2025-11-30T10:00:00.000Z", "ended_utc": "2025-11-30T11:00:00.000Z"}
    fail = Event(trigger_id="grasp", start=T0, end=T0, labels={"outcome": "fail"}, values={"x": 0.55, "y": 0.0})
    ok = Event(trigger_id="grasp", start=T0 + 9, end=T0 + 9, labels={"outcome": "ok"}, values={"x": 0.9, "y": 0.0})
    query = Query(event="grasp", where="labels['outcome'] == 'fail'", robot="bam_arm_1", tags={"suite": "heldout"},
                  region=Region("cell", (0.5, 0.0, 0.0), 0.1))
    assert query.matches(run, fail) and not query.matches(run, ok)
    assert not query.matches({**run, "robot": "other"}, fail)
    assert not query.matches({**run, "tags": {}}, fail)
    assert not Query(event="pick").matches(run, fail)
    assert Query(time=TimeRange(T0 - 1, T0 + 1)).matches(run, fail)
    assert not Query(time=TimeRange(T0 + 1, T0 + 5)).matches(run, fail)
    assert Query(robot="bam_arm_1").matches(run)  # a run-level query needs no event
    assert query.span(fail) == TimeRange(T0, T0)
    assert Query(pad=Window(2.0, 3.0)).span(fail) == TimeRange(T0 - 2, T0 + 3)


def test_query_sample_is_stable_and_seeded():
    keys = [f"run-{i}:{i * 0.5}" for i in range(2000)]
    quarter = Query(sample=0.25, seed=3)
    kept = [k for k in keys if quarter.sampled(k)]
    assert kept == [k for k in keys if Query(sample=0.25, seed=3).sampled(k)]  # same answer every time, every process
    assert 0.2 < len(kept) / len(keys) < 0.3
    assert kept != [k for k in keys if Query(sample=0.25, seed=4).sampled(k)]
    assert all(Query().sampled(k) for k in keys) and not any(Query(sample=0.0).sampled(k) for k in keys)


# ── the predicate grammar ────────────────────────────────────────────────────

RUN = {"robot": "bam_arm_1", "deployment": "cell_7", "kind": "fault", "keep": False, "tags": {"suite": "heldout"},
       "run_id": "r1", "bytes_total": 2_000}
GRASP = Event(trigger_id="grasp", start=T0, end=T0, labels={"outcome": "fail", "object": "bottle"},
              values={"force_n": 12.5})

TRUE = [
    "",  # empty matches everything
    "event == 'grasp'",
    "trigger_id == 'grasp'",  # fleet_pool's spelling, kept as an alias of `event`
    "event == 'grasp' and labels['outcome'] == 'fail' and values['force_n'] > 10",
    "labels['object'] in ('bottle', 'can')",
    "kind == 'fault' or keep",
    "not keep",
    "tags['suite'] == 'heldout'",
    "robot != 'other' and deployment == 'cell_7'",
    "values['force_n'] >= 12.5 and values['force_n'] < 13",
    "5 < values['force_n'] <= 20",
    "labels['missing'] == None",
    "bytes_total > 1000",
    "run_id in ['r1', 'r2']",
    "labels['outcome'] not in ('ok',)",
]
FALSE = [
    "event == 'pick'",
    "values['force_n'] > 20",
    "values['missing'] > 3",  # a missing number compares False, never raises
    "labels['outcome'] < 3",  # mismatched types compare False, never raises
    "tags['suite'] == 'other'",
]
REJECTED = [
    "__import__('os').system('ls')",  # calls
    "labels.get('x')",  # attribute access
    "event.__class__",
    "open('/etc/passwd')",
    "lambda: 1",
    "[x for x in tags]",
    "values['force_n'] ** 99999999",  # arithmetic is not part of the grammar
    "values['force_n'] + 1 > 2",
    "unknown_field == 1",  # a typo must not read as "matches nothing"
    "labels[event] == 'x'",  # keys are string literals
    "event == 'grasp' and",  # not an expression
    "x := 1",
    "'a' * 10**9",
    "event == 'x' if keep else True",
    "labels",  # a bare mapping is not a condition
]


@pytest.mark.parametrize("text", TRUE)
def test_predicate_true(text):
    assert predicate.compile(text)(predicate.scope(RUN, GRASP)) is True


@pytest.mark.parametrize("text", FALSE)
def test_predicate_false(text):
    assert predicate.compile(text)(predicate.scope(RUN, GRASP)) is False


@pytest.mark.parametrize("text", REJECTED)
def test_predicate_rejects_unsafe_or_wrong(text):
    with pytest.raises(ValueError):
        predicate.compile(text)


def test_predicate_limits_and_names():
    with pytest.raises(ValueError):
        predicate.compile("event == 'x' and " * 500 + "keep")  # bounded size
    compiled = predicate.compile("event == 'grasp' and kind == 'fault'")
    assert compiled.names == {"event", "kind"} and compiled.uses_events
    assert not predicate.compile("kind == 'fault'").uses_events
    # with no event, event fields read as None / {} so a run-level clause decides alone
    assert predicate.compile("kind == 'fault' or event == 'grasp'")(predicate.scope(RUN)) is True
    assert predicate.compile("labels['outcome'] == 'fail'")(predicate.scope(RUN)) is False
    # an event given as a mapping (a run's events.jsonl row) works too
    row = {"name": "grasp", "fields": {"outcome": "fail", "force_n": 12.5}}
    assert predicate.compile("event == 'grasp' and values['force_n'] > 10 and labels['outcome'] == 'fail'")(
        predicate.scope(RUN, row))


def test_trigger_and_replication_share_the_grammar():
    trigger = Trigger(id="grasp_fail", when="event == 'grasp' and labels['outcome'] == 'fail'",
                      window=Window(5.0, 2.0), budget_per_day=10)
    assert trigger.predicate()(predicate.scope(RUN, GRASP))
    free_text = Trigger(id="claw", when="claw.closed and not claw.holding", window=Window(1.0, 1.0), budget_per_day=1)
    with pytest.raises(ValueError):  # free text still constructs (additive), but is refused when evaluated
        free_text.predicate()
    replication = Replication(source="edge", dest="pool", max_bytes_per_s=1_000_000, filter="kind == 'fault' or keep")
    assert replication.predicate()(predicate.scope(RUN)) is True
    assert Replication(source="edge", dest="pool", max_bytes_per_s=1).predicate()(predicate.scope(RUN)) is True
