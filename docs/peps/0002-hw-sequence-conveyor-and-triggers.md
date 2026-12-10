---
type: decision
id: "0002"
title: "belt moves and trigger waits in a HwCommandSequence"
package: robot_msgs
status: accepted
date: 2026-12-01
tags: [decision]
---

# PEP 0002 — belt moves and trigger waits in a HwCommandSequence

- **Status:** accepted 2026-12-01 (robot_msgs 0.14). A contract barrier: it landed alone, before any skill uses it.
- **Adds to `robot_msgs.control`:** `ConveyorCommand`, `WaitFor`, `Emit`, `SignalDelta` (and re-exports `SignalCondition`),
  device kinds `conveyor` / `sensor` / `trigger`, `TriggerRecord`, `Recording.triggers`, `CaptureRecord.signals`,
  `Detector`, `signal_address`, and `run_hw_sequence(..., clock=, sleep=)`.
- **Additive only.** Every existing plan checks, serialises and runs exactly as before. The one relaxed rule: a capture's
  look-back for its settled joint sequence skips the new arm-neutral steps (belt moves, waits, emits). No existing plan can
  contain them, so no existing verdict changes.
- **Request:** Zach, 2026-12-01: *"Driving the conveyor belt forward and backwards is 100% a hwCommand with conveyor commands
  mixed in with image capture commands ... We can have commands that are like wait for trigger ... keep the skill simpler:
  it outputs the static description and our more general hwCommandController executes it (preferred — you just need to
  extend it to deal with triggers). It seems a lot of our controllers basically need to be able to receive and send
  triggers."*

## The types

| Type | Fields | Runner behaviour |
|---|---|---|
| `ConveyorCommand` | `mode` run / move_by / move_to / stop; `velocity` m/s, `distance` m, `position` m, `speed` m/s | `device.convey(cmd)`; `run` returns at once and the belt keeps moving through later steps; the rest block |
| `SignalCondition` | `signal`, `op`, `threshold` (the C6 guard, reused) | `signals[signal] <op> threshold`; a missing or NaN signal never holds |
| `SignalDelta` | `signal`, `at_least` | `|signal - its value when the wait began| >= at_least` (an encoder distance, a pulse count) |
| `WaitFor` | `until`, `timeout_s`, `mode` all/any, `name`, `fail_when`, `on_timeout` abort/continue, `poll_s` | polls `signals()` on the devices its guards name; records a `TriggerRecord` fired / timeout / failed |
| `Emit` | `name`, `payload` (JSON) | counts as the signal `"<device>/<name>"`, recorded, passed to a bound device's `emit()` if any |

Signals are named `"<device address>/<name>"`. Any device can publish them with `signals() -> {name: float}`: a belt
(`position_m`), a detector over a camera stream (`corner_fraction`, `centre_offset_m`), a hardware trigger counter. A
detector is runtime glue (`Detector(camera, detect)`), bound like a camera; the plan only holds the thresholds.

`check()` adds: `signal` (a guard names no declared device), `kind` for `ConveyorCommand` and `Emit`, and
`conveyor_running` (a plan that ends with a belt still running). The runner stops every belt it left running when a step
fails or the run is interrupted.

## Why

- **Static description, generic executor.** A calibration skill stays a pure function that returns data, so it crosses
  like_keras/dora and is checked before any I/O, as every other skill plan already is. The coordination loop is written once.
- **Named float signals, not an ArUco step.** The same `WaitFor` serves a ChArUco board in view, a belt travel budget, a
  contact flag or a pulse from another controller. `TouchOffSpec`'s guarded press is the same pattern on joint channels.
- **Reuse the C6 guard.** `SignalCondition` is already the guard a `ConditionalJointTrajectory` branches on; one guard
  type for both keeps a C++ executor to one evaluator.

## Reference behaviour

The first conveyor calibration (bam_brain `af5b42d`, 2024-12-06; later bam_calibration `conveyor_calibration.py`): belt at
a fixed speed until `CharucoDetector.detectBoard` sees more than 90 % of the inner corners, then until it falls below 50 %,
stop, read the belt encoder, reverse, 10–20 s per leg. In this vocabulary each leg is `ConveyorCommand.run(v)`,
`WaitFor(corner_fraction >= 0.9)`, `WaitFor(corner_fraction < 0.5)`, `ConveyorCommand.stop()`, with `CaptureRecord.signals`
holding the belt position. The worked example is `robot_skills.charuco_conveyor_sweep_sequence`.

## Prior art

IEC 61131-3 SFC transitions (a step waits on a guard, with a timer), UR "Wait for DI" and "Move until", ABB `WaitDI`.
