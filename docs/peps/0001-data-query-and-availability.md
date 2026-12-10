---
type: decision
id: "0001"
title: "run data's outer API: Query, Clip, Availability, the predicate grammar"
package: robot_msgs
status: accepted
date: 2026-11-30
tags: [decision]
---

# PEP 0001 — run data's outer API: Query, Clip, Availability, the predicate grammar

- **Status:** accepted 2026-11-30. This is a contract barrier: it landed alone, before the three data tracks migrate.
- **Adds to `robot_msgs.data`:** `TimeRange`, `Region`, `Availability` / `AVAILABILITY`, `Clip`, `Query`,
  `Event.values`, `predicate`, and `Trigger.predicate()` / `Replication.predicate()`.
- **Additive only.** Every existing type, field and serialised dict keeps its meaning. `Event.values` defaults to
  empty, and `Trigger.when` / `Replication.filter` still accept the free text they accepted before.
- **Request:** Zach, 2026-11-30, *"once we finalize the outer APIs I don't care how the inners work"*. Spec: vault
  note `Projects/robot_msgs/Run Data Black Boxes — Metrics, Options and the Frozen Outer API (2026-11-30).md` §5–6.

## Why

Run data is three black boxes: Save/Load (data_recorder), Upload/Download (fleet_pool) and Storage Monitor. Before
this PEP, each had its own way of saying "which data" and "is it here":
- data_recorder had `query(name, where={...}, pad_s)` and `Gap.reason`;
- fleet_pool had its own `Query` (with `near=(x, y, r)` over labels named x and y), `Span.status` and a filter
  grammar in `rules.py`.

The same question takes four forms: the dashboard's selection, a training set's definition, an upload policy's filter
and a download. This PEP gives it one type, one answer type, one availability vocabulary and one condition grammar.
How each box works inside stays its own business.

## The types

| Type | Fields | Notes |
|---|---|---|
| `TimeRange` | `start`, `end` (s) | closed; `contains`, `overlaps`, `duration_s` |
| `Region` | `frame`, `center (x, y, z)` m, `radius_m` | `contains((x, y[, z]))`; a 2-D point is checked in the plane |
| `Availability` | `here`, `at_edge`, `in_pool`, `retired`, `unrecorded`, `missing` | plain strings; `AVAILABILITY` lists them |
| `Clip` | `run_id`, `start`, `end`, `event: Event \| None`, `availability`, `gaps: ((TimeRange, availability), …)` | what a query returns everywhere; no messages inline |
| `Query` | `event`, `where`, `pad: Window`, `time: TimeRange`, `robot`, `deployment`, `kind`, `tags`, `region`, `topics`, `fidelity` (best/full/low), `sample`, `seed`, `include` (streams/media/attachments) | the ONE selection; defaults select everything; a list is a union |
| `Event.values` | `((key, float), …)`, default `()` | numbers stay numbers; text stays in `labels` |

`Query` also carries the evaluation every box shares, so the boxes can't drift apart:
- `matches(run_json, event=None)`: run-level fields only, or everything when an event is given;
- `span(event)`: the event widened by `pad`;
- `sampled(key)`: stable, by sha256 of `seed` and `key`.

## The predicate grammar (`robot_msgs.data.predicate`)

Moved from fleet_pool's `rules.py`.

- **Fields:**
  - event fields: `event` (`trigger_id` is an alias), `labels['k']` and `values['k']`;
  - run.json fields: `robot`, `deployment`, `kind`, `keep`, `backend`, `name`, `host`, `run_id`, `bytes_total` and `tags['k']`.
- **Literals:** str, number, bool, None, and tuples, lists and sets of them.
- **Operators:** comparisons `== != < <= > >= in not in` (chained comparisons allowed), plus `and`, `or`, `not`.
- **Refused at compile time:** calls, attribute access, arithmetic, comprehensions, `:=`, `if`-expressions, unknown
  fields, non-literal keys, a bare mapping as a condition, and text over 2000 characters.
- **At evaluation:**
  - a missing key reads as None;
  - comparing mismatched types is False, never an exception.

`Query.where` is checked when a Query is constructed. `Trigger.when` and `Replication.filter` are compiled **on use**
(`.predicate()`), because they were free text before this PEP, and refusing that text at construction would break
every policy written before.

## Versioning

Additive changes only: a new field gets a default, and nothing is renamed, removed or given a new meaning or unit.
A breaking change needs a new PEP and new type names.

## Tests

`tests/test_data_query.py` covers:
- the round-trips;
- the table of true, false and rejected predicates, including `__import__`, attribute access, `**`, lambdas,
  comprehensions and unknown fields;
- that sampling is stable;
- that `Event` still decodes from dicts written before `values` existed.

Five mutants of the grammar (calls allowed, unknown fields allowed, type errors raising, no size bound, number fields
not reaching `values`) all turn it red.
