// robot_msgs' JointCommandController law in C++: the twin of src/robot_msgs/control/joint_command_controller.py.
//
// Header-only, the C++ standard library only. The Python reference is the law; this file follows it statement for
// statement (the Python names are kept in the comments) so tests/test_cpp_parity_jcc.py can hold the two equal bit for
// bit. What lives here: every number on the tick path (each joint's writer, each run's drives, program counter, clock,
// wait, dwell timers, anchors, windows, the guard, the watchdog clear, fault reaction, releases). What does not: words
// and Python objects. Each change the Python side must mirror (an event, a record, a result, a writer's reason) is
// written, in order, to an effects buffer the adapter drains; a trajectory follower, an excitation, a contact detector
// and a hard-stop or zero-crossing reduction are Python objects, so the law asks the adapter through one callback.
//
// WHY Python's min/max spelled out (py_min, py_max): Python's min(a, b) returns a unless b < a, so with a NaN the answer
// depends on the order; std::min/std::max do not promise that.
//
// Allocation: a submit allocates its run and program; a tick allocates nothing except when a Settled(position) or
// Ringing window outgrows the 256 samples reserved for it.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace robot_msgs {
namespace jcc {

constexpr int kMaxNames = 64;  // controller joints first, then any other name a program reads
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
// STALL = Stall(joint="_"): lead 0.06 rad, speed 0.01 rad/s, dwell 0.2 s
constexpr double kStallLead = 0.06, kStallSpeed = 0.01, kStallDwell = 0.2;
constexpr double kTimeoutFactor = 1.5, kTimeoutMarginS = 1.0;
constexpr int kWatchdogStopCooldownTicks = 3;

inline double py_min(double a, double b) { return b < a ? b : a; }
inline double py_max(double a, double b) { return b > a ? b : a; }

// ── the program, as the adapter flattens it at submit ──────────────────────────────────────────────────────────────
enum Mode : int32_t {  // drive modes and JointCommand modes share the codes
  kLimp = 0, kStop, kBrake, kHold, kRamp, kVelocity, kEffort, kEffortRamp, kExcite, kRelay, kHeat, kFollow,
  kPosition, kMoveBy, kDefine
};
enum StepKind : int32_t { kCommand = 0, kDelay = 1, kCondition = 2 };
enum PredKind : int32_t {
  kElapsed = 0, kReached, kSettled, kStallP, kEffortStall, kInCollision, kTravelEnd, kFollowEnded, kDrift,
  kRinging, kTrackingError, kAbove, kBelow, kRelaySwitches
};
enum Channel : int32_t { kPositionC = 0, kVelocityC, kEffortC, kTemperatureC, kVoltageC };
enum ReduceKind : int32_t { kNoReduce = 0, kReduce = 1, kZero = 2 };

struct JC {  // one JointCommand
  int32_t mode, joint, ref, pad;  // joint: a name id, -1 = ALL_JOINTS; ref: the adapter's index of the command
  double position, distance, speed, max_effort, feedforward, velocity, stiffness, damping, rate, limit, amplitude,
      level_low, level_high, hysteresis, d_axis_current;
};
struct Pred {  // one predicate; joints/watched index the int pool
  int32_t kind, joint, slot, measure, has_effort, channel, n, jfirst, jcount, wfirst, wcount, pad;
  double a, b, c, d;
};
struct Rec {  // one Record (or a Condition's sample)
  int32_t joint, channel, ref, pad;
};
struct Step {
  int32_t kind, first, count, ffirst, fcount, mode_any, has_timeout, reduce_kind, rfirst, rcount, sample, gfirst,
      gcount, reduce_joint, pad0, pad1;
  double seconds;  // Delay seconds, or a Condition's timeout
};
struct Group {  // one follow group of a Command: its joints in the int pool
  int32_t first, count, external, pad;
};

// ── effects: what the adapter mirrors, in order ────────────────────────────────────────────────────────────────────
enum EffectKind : int32_t {
  kEffFollowAbort = 1,  // a = follow ref, b = was running; x = time
  kEffConditionDone,    // a = step; x = time
  kEffAbortFail,        // a = step, b = fail index; mask = TrackingError positions; x = time
  kEffAbortTimeout,     // a = step; x = wait timeout, y = time
  kEffGuard,            // joint, a = abort?; x = limit, y = speed, z = time
  kEffDone,             // a = primitives
  kEffRelay,            // joint, a = switches; x = time
  kEffRecord,           // a = record ref, b = channel; x = stamp, y = value
  kEffTouch,            // a = record ref; x = value
  kEffSample,           // a = sample ref; x = position, y = effort
  kEffShift,            // joint; x = shift
  kEffResult,           // a = status code, b = reason kind (0 own, 1 fault: c = fault code, 2 the ending call's); joint
  kEffWriter,           // joint, a = writer kind, b = run id, c = status code (kWhyGoal) or fault code (kWhyFault), d = why kind
  kEffFreed,            // the run slot is free
};
struct Effect {
  int32_t kind, slot, joint, a, b, c, d, pad;
  int64_t mask;
  double x, y, z;
};
enum Status : int32_t { kRunning = 0, kDone, kAborted, kPreempted, kStopped, kFaulted, kRejected };
enum WriterKind : int32_t { kNone = 0, kRun, kSent, kHeld, kLatched, kFaultSlack };
enum WhyKind : int32_t { kWhyGoal = 0, kWhyFault = 1, kWhyStop = 2 };
enum BoardMode : int32_t { kBoardNone = 0, kBoardTimeout = 1, kBoardFault = 2, kBoardOther = 3 };

// the callback: op, a, b, x, out -> int
enum Op : int32_t { kOpCreateFollow = 1, kOpAdvance, kOpWire, kOpEnded, kOpRemaining, kOpPoint, kOpExcite,
                    kOpContact, kOpReduce, kOpFlush };
using Callback = int32_t (*)(int32_t op, int32_t a, int32_t b, int32_t c, double x, double* out);

struct Drive {
  int32_t mode = kLimp;
  double setpoint = kNan, target = kNan, speed = 0.0, velocity = 0.0, effort = 0.0, max_effort = kNan,
         feedforward = 0.0, stiffness = kNan, damping = kNan;
  int32_t follow = -1;  // follow ref
  const JC* experiment = nullptr;
  double elapsed = 0.0;
  int64_t switches = 0;
  bool frozen = false, started = false;
  int32_t direction = 1;

  static Drive make(int32_t mode, double setpoint = kNan, double target = kNan, double speed = 0.0,
                    double velocity = 0.0, double effort = 0.0, double max_effort = kNan, double feedforward = 0.0,
                    double stiffness = kNan, double damping = kNan, const JC* experiment = nullptr) {
    Drive d;
    d.mode = mode; d.setpoint = setpoint; d.target = target; d.speed = speed; d.velocity = velocity;
    d.effort = effort; d.max_effort = max_effort; d.feedforward = feedforward; d.stiffness = stiffness;
    d.damping = damping; d.experiment = experiment;
    d.direction = (mode == kVelocity ? velocity >= 0.0 : target >= setpoint) ? 1 : -1;
    return d;
  }
  bool settled() const { return mode == kHold || (mode == kRamp && setpoint == target); }
  void shift(double by) { setpoint += by; target += by; }
};

struct Slot {  // one predicate key's timer, anchor and window (Python: _timers, _anchors, _windows, _excursions)
  double timer = 0.0;
  bool has_anchor = false;
  double anchor = 0.0;
  std::vector<double> wt, wq;  // window as a deque: [head, end)
  size_t head = 0;
  std::vector<int32_t> side;   // Ringing's sides beside wt
  void clear() { timer = 0.0; has_anchor = false; wt.clear(); wq.clear(); side.clear(); head = 0; }
  size_t size() const { return wt.size() - head; }
  void popleft() { ++head; if (head == wt.size()) { wt.clear(); wq.clear(); side.clear(); head = 0; } }
  void compact() {
    if (head > 0 && wt.size() == wt.capacity()) {
      wt.erase(wt.begin(), wt.begin() + head); wq.erase(wq.begin(), wq.begin() + head);
      if (!side.empty()) side.erase(side.begin(), side.begin() + head);
      head = 0;
    }
  }
};

struct Program {
  std::vector<Step> steps;
  std::vector<JC> jcs;
  std::vector<Pred> preds;
  std::vector<Rec> recs;
  std::vector<Group> groups;
  std::vector<int32_t> pool;  // joints: pairs (name id, slot) for multi-joint predicates; plain ids elsewhere
  int32_t nslots = 0;
};

struct Run {
  int64_t id = 0;
  bool used = false;
  Program prog;
  std::vector<int32_t> joints;  // claimed, in order
  bool claims[kMaxNames] = {};
  Drive drives[kMaxNames];
  bool has_drive[kMaxNames] = {};
  int32_t order[kMaxNames];
  int32_t norder = 0;
  Drive prev[kMaxNames];
  bool has_prev[kMaxNames] = {};
  size_t pc = 0;
  double time = 0.0;
  int64_t ticks = 0;
  int32_t status = kRunning;
  bool waiting = false;
  double wait_start = 0.0, wait_timeout = kInf;
  bool guarded[kMaxNames] = {};
  double max_speed = kNan;  // the sequence's; NaN = None
  bool guard_abort = false;
  bool has_result = false;
  int32_t result_status = kRunning;
  std::vector<Slot> slots;

  void set_drive(int32_t j, const Drive& d) {
    if (!has_drive[j]) { has_drive[j] = true; order[norder++] = j; }
    drives[j] = d;
  }
};

struct Writer {
  int32_t kind = kNone;
  int32_t run = -1;  // run slot
  double position = kNan, velocity = 0.0, feedforward = 0.0, max_effort = 0.0, stiffness = kNan, damping = kNan;
  int32_t mode = 0;  // servo mode (0 position, 1 stop, 2 brake) of a send, or a latch / slack's drive mode
};

// The tick's inputs: arrays over the state's names (s = state index), the maps, board mode per controller joint.
struct TickIn {
  int32_t n_state;
  const double* position;  // never null
  const double* velocity;  // null: ValueError after the clock (the Python order)
  const double* effort;    // null: no efforts
  const double* temperature;
  const double* voltage;
  const int64_t* fault;    // null: no codes
  const int32_t* state_of_name;  // name id -> state index (-1: absent)
  const int32_t* name_of_state;  // state index -> name id (-1: not a name this controller knows)
  const int32_t* board;          // per controller joint: BoardMode
  double stamp;
  int32_t n_names;
};

// The tick's outputs, per controller joint.
struct TickOut {
  double position[kMaxNames], velocity[kMaxNames], feedforward[kMaxNames], max_effort[kMaxNames],
      stiffness[kMaxNames], damping[kMaxNames], heat[kMaxNames];
  int32_t servo_mode[kMaxNames];  // 0 position, 1 stop, 2 brake
  int32_t pre_mode[kMaxNames];    // the same before the watchdog clear's stop
  int32_t clearing[kMaxNames];
  int32_t explicit_gains, any_heat;
  int32_t n_defines;
  int32_t define_name[kMaxNames];
  double define_value[kMaxNames];
  // what the log and the follows read: per joint
  int32_t writer_kind[kMaxNames], writer_run[kMaxNames], has_drive[kMaxNames], drive_mode[kMaxNames],
      drive_frozen[kMaxNames], drive_follow[kMaxNames], drive_ref[kMaxNames], latched_mode[kMaxNames];
  double drive_setpoint[kMaxNames], drive_target[kMaxNames], drive_speed[kMaxNames], drive_velocity[kMaxNames],
      drive_effort[kMaxNames];
  int64_t run_id[kMaxNames];
  // the follows lent out: (run slot, follow ref), in the Python order
  int32_t n_follows;
  int32_t follow_run[kMaxNames], follow_ref[kMaxNames];
  // the running list, in order: slot and program counter
  int32_t n_running;
  int32_t running_slot[64];
  int64_t running_pc[64];
};

class Controller {
 public:
  Controller(int32_t n, const int32_t* slack, const int32_t* on_abort, double policy_max_speed,
             Effect* effects, int64_t* n_effects, int32_t capacity, Callback cb)
      : n_(n), policy_max_speed_(policy_max_speed), effects_(effects), n_effects_(n_effects),
        capacity_(capacity), cb_(cb) {
    for (int32_t j = 0; j < n; ++j) { slack_[j] = slack[j]; on_abort_[j] = on_abort[j]; }
  }

  // ── the calls ────────────────────────────────────────────────────────────────────────────────────────────────
  int32_t running_count() const { return static_cast<int32_t>(running_.size()); }
  bool claimed(int32_t j) const {
    for (int32_t r : running_) if (runs_[r]->claims[j]) return true;
    return false;
  }

  // submit: the run is built by the adapter (program filled) and handed in; returns its slot.
  int32_t new_slot() {
    for (size_t i = 0; i < runs_.size(); ++i) if (!runs_[i]->used) { reset(*runs_[i]); runs_[i]->used = true; return static_cast<int32_t>(i); }
    runs_.emplace_back(new Run());
    runs_.back()->used = true;
    return static_cast<int32_t>(runs_.size() - 1);
  }
  Run& run(int32_t slot) { return *runs_[slot]; }

  void submit(int32_t slot) {
    Run& run = *runs_[slot];
    run.slots.assign(run.prog.nslots, Slot());
    for (auto& s : run.slots) { s.wt.reserve(256); s.wq.reserve(256); s.side.reserve(256); }
    for (int32_t j : run.joints) {
      const Writer& w = writer_[j];
      if (w.kind == kRun && runs_[w.run]->has_drive[j]) {
        run.prev[j] = runs_[w.run]->drives[j]; run.has_prev[j] = true;
      } else if (w.kind == kHeld) {
        run.prev[j] = Drive::make(kHold, w.position, w.position, 0.0, 0.0, 0.0, w.max_effort, w.feedforward,
                                  w.stiffness, w.damping);
        run.has_prev[j] = true;
      }
    }
    std::vector<int32_t> olds;
    for (int32_t r : running_) {
      bool overlap = false;
      for (int32_t j : run.joints) if (runs_[r]->claims[j]) overlap = true;
      if (overlap) olds.push_back(r);
    }
    for (int32_t r : olds) end(r, kPreempted, run.claims);
    running_.push_back(slot);
    for (int32_t j : run.joints) { writer_[j] = Writer(); writer_[j].kind = kRun; writer_[j].run = slot; }
    collect();
  }

  // stop: `named` marks the controller joints named (unknown names are the adapter's).
  void stop(const bool* named) {
    std::vector<int32_t> hit;
    for (int32_t r : running_) for (int32_t j : runs_[r]->joints) if (named[j]) { hit.push_back(r); break; }
    for (int32_t r : hit) end(r, kStopped, named);
    for (int32_t j = 0; j < n_; ++j) if (named[j]) { writer_[j] = Writer(); writer_[j].kind = kLatched; writer_[j].mode = kStop; }
    collect();
  }

  void send(int32_t j, double position, double velocity, double feedforward, double max_effort, double stiffness,
            double damping, int32_t servo_mode) {
    Writer w; w.kind = kSent; w.position = position; w.velocity = velocity; w.feedforward = feedforward;
    w.max_effort = max_effort; w.stiffness = stiffness; w.damping = damping; w.mode = servo_mode;
    writer_[j] = w;
    collect();
  }

  // tick: 0, or -1 = no velocities (raised after the clock and the watchdog's bookkeeping), -2 = a callback raised
  int32_t tick(const TickIn& in, double dt, TickOut& out) {
    in_ = &in;
    failed_ = false;
    time_ += dt;
    ticks_ += 1;
    bool clearing[kMaxNames] = {};
    bool any_clearing = false;
    for (int32_t j = 0; j < n_; ++j) {  // _watchdog_latched
      if (in.board[j] != kBoardTimeout || (writer_[j].kind == kLatched && writer_[j].mode == kStop)) continue;
      if (clearing_has_[j] && ticks_ - clearing_sent_[j] < kWatchdogStopCooldownTicks) continue;
      clearing_has_[j] = true; clearing_sent_[j] = ticks_;
      clearing[j] = true; any_clearing = true;
    }
    if (in.velocity == nullptr) { in_ = nullptr; return -1; }
    for (int32_t k = 0; k < in.n_names; ++k) {
      int32_t s = in.state_of_name[k];
      measured_[k] = s < 0 ? kNan : in.position[s];
      velocity_[k] = s < 0 ? kNan : in.velocity[s];
      has_effort_[k] = in.effort != nullptr && s >= 0;
      effort_[k] = has_effort_[k] ? in.effort[s] : kNan;
    }
    for (const auto& pe : pending_end_) {  // _pending_end
      release(pe.run, kWhyGoal, runs_[pe.run]->result_status, pe.taken, false);
    }
    pending_end_.clear();
    react_to_faults(in);
    if (failed_) return finish(-2);

    out.n_defines = 0;
    bool def_has[kMaxNames] = {};
    int32_t def_pos[kMaxNames];
    int32_t seen[kMaxNames]; int32_t nseen = 0;
    distinct_runs(seen, nseen);
    contacts_asked_ = false;
    for (int32_t i = 0; i < nseen; ++i) {
      Run& run = *runs_[seen[i]];
      if (any_clearing) relatch(run, clearing);
      double view[kMaxNames];
      std::memcpy(view, measured_, sizeof(double) * in.n_names);
      int32_t nd = 0; int32_t dn[kMaxNames]; double dv[kMaxNames];
      run_tick(seen[i], dt, view, clearing, dn, dv, nd);
      if (failed_) return finish(-2);
      for (int32_t k = 0; k < nd; ++k) {
        if (!def_has[dn[k]]) { def_has[dn[k]] = true; def_pos[dn[k]] = out.n_defines++; out.define_name[def_pos[dn[k]]] = dn[k]; }
        out.define_value[def_pos[dn[k]]] = dv[k];
      }
      settle(seen[i]);
    }
    wire(in, clearing, out);
    // the follows lent out (Run.lent per run, runs in writer order)
    out.n_follows = 0;
    distinct_runs(seen, nseen);
    for (int32_t i = 0; i < nseen; ++i) {
      Run& run = *runs_[seen[i]];
      int32_t refs[kMaxNames]; int32_t nrefs = 0;
      for (int32_t o = 0; o < run.norder; ++o) {
        int32_t j = run.order[o];
        const Drive& d = run.drives[j];
        if (d.mode != kFollow || !follow_external(run, d.follow)) continue;
        if (!(writer_[j].kind == kRun && writer_[j].run == seen[i])) continue;
        bool dup = false;
        for (int32_t k = 0; k < nrefs; ++k) if (refs[k] == d.follow) dup = true;
        if (!dup) refs[nrefs++] = d.follow;
      }
      for (int32_t k = 0; k < nrefs; ++k) { out.follow_run[out.n_follows] = seen[i]; out.follow_ref[out.n_follows++] = refs[k]; }
    }
    out.n_running = 0;
    for (int32_t r : running_) {
      if (out.n_running >= 64) break;
      out.running_slot[out.n_running] = r; out.running_pc[out.n_running++] = static_cast<int64_t>(runs_[r]->pc);
    }
    collect();
    return finish(0);
  }

 private:
  struct PendingEnd { int32_t run; bool taken[kMaxNames]; };

  int32_t finish(int32_t code) { in_ = nullptr; return code; }

  void reset(Run& run) {
    run.~Run();
    new (&run) Run();
  }

  void emit(const Effect& e) {
    if (*n_effects_ >= capacity_) { cb_(kOpFlush, 0, 0, 0, 0.0, nullptr); }
    effects_[(*n_effects_)++] = e;
  }
  Effect effect(int32_t kind, int32_t slot, int32_t joint = -1) {
    Effect e; std::memset(&e, 0, sizeof(e)); e.kind = kind; e.slot = slot; e.joint = joint; return e;
  }
  int32_t call(int32_t op, int32_t a, int32_t b, int32_t c, double x, double* out) {
    int32_t r = cb_(op, a, b, c, x, out);
    if (r == -999) failed_ = true;
    return r;
  }

  void distinct_runs(int32_t* seen, int32_t& nseen) {
    nseen = 0;
    for (int32_t j = 0; j < n_; ++j) {
      if (writer_[j].kind != kRun) continue;
      bool dup = false;
      for (int32_t k = 0; k < nseen; ++k) if (seen[k] == writer_[j].run) dup = true;
      if (!dup) seen[nseen++] = writer_[j].run;
    }
  }

  bool follow_external(Run&, int32_t ref) {
    double out[1];
    return call(kOpEnded, ref, 1, 0, 0.0, out) == 1;  // b = 1: ask "external?"
  }

  // runs no writer, the running list or a pending end refers to are freed (the adapter drops its side)
  void collect() {
    for (size_t i = 0; i < runs_.size(); ++i) {
      Run& run = *runs_[i];
      if (!run.used) continue;
      bool live = false;
      for (int32_t r : running_) if (r == static_cast<int32_t>(i)) live = true;
      for (const auto& pe : pending_end_) if (pe.run == static_cast<int32_t>(i)) live = true;
      for (int32_t j = 0; j < n_ && !live; ++j) if (writer_[j].kind == kRun && writer_[j].run == static_cast<int32_t>(i)) live = true;
      if (!live) { run.used = false; emit(effect(kEffFreed, static_cast<int32_t>(i))); }
    }
  }

  void drop_running(int32_t slot) {
    for (size_t i = 0; i < running_.size(); ++i) if (running_[i] == slot) { running_.erase(running_.begin() + i); return; }
  }

  void result(int32_t slot, int32_t status, int32_t reason_kind = 0, int32_t joint = -1, int32_t code = 0) {
    Run& run = *runs_[slot];
    run.has_result = true; run.result_status = status;
    Effect e = effect(kEffResult, slot, joint); e.a = status; e.b = reason_kind; e.c = code;
    emit(e);
  }

  void end(int32_t slot, int32_t status, const bool* taken) {  // _end
    Run& run = *runs_[slot];
    if (!run.has_result) result(slot, status, 2);
    run.status = status;
    drop_running(slot);
    PendingEnd pe; pe.run = slot;
    for (int32_t j = 0; j < kMaxNames; ++j) pe.taken[j] = taken[j];
    pending_end_.push_back(pe);
  }

  void settle(int32_t slot) {  // _settle
    Run& run = *runs_[slot];
    if (run.status == kRunning || run.has_result) return;
    result(slot, run.status);
    drop_running(slot);
    if (run.status == kAborted) {
      bool none[kMaxNames] = {};
      release(slot, kWhyGoal, kAborted, none, true);
    }
  }

  void release(int32_t slot, int32_t why, int32_t status, const bool* taken, bool use_policy) {  // _release
    Run& run = *runs_[slot];
    for (int32_t j : run.joints) {
      if (taken[j] || !(writer_[j].kind == kRun && writer_[j].run == slot)) continue;
      writer_[j] = ending(run, j, measured_[j], use_policy);
      Effect e = effect(kEffWriter, slot, j); e.a = writer_[j].kind; e.b = static_cast<int32_t>(run.id); e.c = status; e.d = why;
      emit(e);
    }
  }

  Writer ending(Run& run, int32_t j, double measured, bool use_policy) {  // _Run.ending
    Writer w;
    int32_t action = use_policy ? on_abort_[j] : 0;  // 1 hold, 2 brake
    bool has = run.has_drive[j];
    const Drive& d = run.drives[j];
    auto latched = [&](int32_t mode) { w.kind = kLatched; w.mode = mode; return w; };
    auto held = [&](double cap, double ff, double st = kNan, double dp = kNan) {
      w.kind = kHeld; w.position = measured; w.max_effort = cap; w.feedforward = ff; w.stiffness = st; w.damping = dp;
      return w;
    };
    if (action == 2) return latched(kBrake);
    if (action == 1 && (!has || d.mode == kStop || d.mode == kBrake || d.mode == kLimp)) return held(kNan, 0.0);
    if (!has) return latched(kLimp);
    if (d.mode == kHeat && action != 1) return latched(kStop);
    if (d.mode == kStop || d.mode == kBrake || d.mode == kLimp) return latched(d.mode);
    if (d.mode == kEffort) return held(std::fabs(d.effort), 0.0);
    if (d.mode == kFollow) { double out[1]; call(kOpRemaining, d.follow, 1, 0, 0.0, out); return held(out[0], 0.0); }
    return held(d.max_effort, d.feedforward, d.stiffness, d.damping);
  }

  void react_to_faults(const TickIn& in) {  // _react_to_faults, in the state's order
    for (int32_t s = 0; s < in.n_state; ++s) {
      int32_t j = in.name_of_state[s];
      int64_t code = in.fault == nullptr ? 0 : in.fault[s];
      int32_t board = (j >= 0 && j < n_) ? in.board[j] : kBoardNone;
      if (board != kBoardFault && code == 0) continue;
      if (j < 0 || j >= n_) continue;  // not one of the controller's joints
      if (writer_[j].kind == kFaultSlack) continue;
      if (writer_[j].kind == kRun && !runs_[writer_[j].run]->has_result) {
        int32_t slot = writer_[j].run;
        result(slot, kFaulted, 1, j, static_cast<int32_t>(code));
        drop_running(slot);
        bool taken[kMaxNames] = {};
        taken[j] = true;
        release(slot, kWhyGoal, kFaulted, taken, true);
      }
      writer_[j] = Writer(); writer_[j].kind = kFaultSlack; writer_[j].mode = slack_[j];
      Effect e = effect(kEffWriter, -1, j); e.a = kFaultSlack; e.c = static_cast<int32_t>(code); e.d = kWhyFault;
      emit(e);
    }
  }

  void relatch(Run& run, const bool* clearing) {
    for (int32_t j = 0; j < n_; ++j) {
      if (!clearing[j] || !run.has_drive[j]) continue;
      Drive& d = run.drives[j];
      if (d.mode == kRamp || d.mode == kVelocity || d.mode == kHold) {
        d.setpoint = measured_[j];
        if (d.mode != kRamp) d.target = measured_[j];
      }
    }
  }

  // ── one run's tick (_Run.tick) ─────────────────────────────────────────────────────────────────────────────────
  void abort(Run& run) { if (run.status == kRunning) run.status = kAborted; }

  void run_tick(int32_t slot, double dt, double* view, const bool* clearing, int32_t* dn, double* dv, int32_t& nd) {
    Run& run = *runs_[slot];
    dt = run.ticks == 0 ? 0.0 : dt;
    run.ticks += 1;
    run.time += dt;
    {
      int32_t refs[kMaxNames]; int32_t nrefs = 0;
      for (int32_t o = 0; o < run.norder; ++o) {
        const Drive& d = run.drives[run.order[o]];
        if (d.mode != kFollow) continue;
        bool dup = false;
        for (int32_t k = 0; k < nrefs; ++k) if (refs[k] == d.follow) dup = true;
        if (!dup) refs[nrefs++] = d.follow;
      }
      for (int32_t k = 0; k < nrefs; ++k) {
        double out[1];
        int32_t aborted = call(kOpAdvance, refs[k], slot, 0, dt, out);
        if (failed_) return;
        if (aborted == 1) {
          Effect e = effect(kEffFollowAbort, slot); e.a = refs[k]; e.b = run.status == kRunning; e.x = run.time;
          emit(e);
          abort(run);
        }
      }
    }
    for (int32_t o = 0; o < run.norder; ++o) { advance(run.drives[run.order[o]], dt); if (failed_) return; }
    bool first = true;
    const Program& p = run.prog;
    while (run.status == kRunning && run.pc < p.steps.size()) {
      const Step& step = p.steps[run.pc];
      if (step.kind == kCommand) {
        apply(slot, step, view, dn, dv, nd);
        if (failed_) return;
        run.pc += 1;
        continue;
      }
      double step_dt;
      if (!run.waiting) { begin_wait(run, step); if (failed_) return; step_dt = 0.0; }
      else step_dt = first ? dt : 0.0;
      first = false;
      if (step.kind == kDelay) {
        if (run.time - run.wait_start + 1e-9 >= step.seconds) { end_wait(run); continue; }
        break;
      }
      if (step.sample >= 0) {
        const Rec& r = p.recs[step.sample];
        Effect e = effect(kEffSample, slot, r.joint); e.a = r.ref; e.x = view[r.joint];
        e.y = has_effort_[r.joint] ? effort_[r.joint] : kNan;
        emit(e);
        capture(slot, r, kPositionC);
        capture(slot, r, kEffortC);
        if (r.channel == kVelocityC) capture(slot, r, kVelocityC);
      }
      int32_t fail = -1; int64_t mask = 0;
      int32_t outcome = evaluate(run, step, view, step_dt, fail, mask);
      if (failed_) return;
      if (outcome == 1) {
        for (int32_t k = 0; k < step.rcount; ++k) {
          const Rec& r = p.recs[step.rfirst + k];
          capture(slot, r, r.channel);
          if (r.channel == kPositionC) { Effect e = effect(kEffTouch, slot, r.joint); e.a = r.ref; e.x = view[r.joint]; emit(e); }
        }
        { Effect e = effect(kEffConditionDone, slot); e.a = static_cast<int32_t>(run.pc); e.x = run.time; emit(e); }
        for (int32_t k = 0; k < step.count; ++k) {
          const Pred& q = p.preds[step.first + k];
          if (q.kind != kRelaySwitches) continue;
          if (run.has_drive[q.joint] && run.drives[q.joint].mode == kRelay)
            run.set_drive(q.joint, finish_experiment(run.drives[q.joint], view[q.joint]));
        }
        end_wait(run);
        continue;
      }
      if (outcome == 2) {
        Effect e = effect(kEffAbortFail, slot); e.a = static_cast<int32_t>(run.pc); e.b = fail; e.mask = mask; e.x = run.time;
        emit(e);
        abort(run);
        break;
      }
      if (run.time - run.wait_start + 1e-9 >= run.wait_timeout) {
        Effect e = effect(kEffAbortTimeout, slot); e.a = static_cast<int32_t>(run.pc); e.x = run.wait_timeout; e.y = run.time;
        e.b = run.status == kRunning;
        emit(e);
        abort(run);
      }
      break;
    }
    if (run.pc < p.steps.size() || !std::isnan(policy_max_speed_)) guard(slot);
    if (run.status == kRunning && run.pc >= p.steps.size()) {
      run.status = kDone;
      Effect e = effect(kEffDone, slot); e.a = static_cast<int32_t>(p.steps.size()); emit(e);
    }
    if (run.status != kRunning) {
      for (int32_t o = 0; o < run.norder; ++o) {
        int32_t j = run.order[o];
        if (run.status == kDone && run.drives[j].experiment != nullptr) run.drives[j] = finish_experiment(run.drives[j], view[j]);
        run.drives[j].frozen = true;
      }
    } else {
      for (int32_t o = 0; o < run.norder; ++o) {
        int32_t j = run.order[o];
        Drive& d = run.drives[j];
        if (d.mode == kRelay && !(j < n_ && clearing[j]) && observe_relay(d, view[j])) {
          Effect e = effect(kEffRelay, slot, j); e.a = static_cast<int32_t>(d.switches); e.x = run.time; emit(e);
        }
      }
    }
  }

  static Drive finish_experiment(const Drive& d, double measured) {
    if (d.mode == kHeat) return Drive::make(kStop);
    return Drive::make(kHold, measured, measured, 0.0, 0.0, 0.0, d.max_effort);
  }

  void capture(int32_t slot, const Rec& r, int32_t channel) {  // _capture: read from the state, not the view
    const TickIn& in = *in_;
    int32_t s = in.state_of_name[r.joint];
    const double* values = channel == kPositionC ? in.position : channel == kVelocityC ? in.velocity : in.effort;
    Effect e = effect(kEffRecord, slot, r.joint); e.a = r.ref; e.b = channel; e.x = in.stamp;
    e.y = values == nullptr ? kNan : values[s];
    emit(e);
  }

  void advance(Drive& d, double dt) {  // _Drive.advance
    if (d.mode == kRamp) {
      double remaining = d.target - d.setpoint;
      double step = d.speed * dt;
      d.setpoint = std::fabs(remaining) <= step ? d.target : d.setpoint + std::copysign(step, remaining);
    } else if (d.mode == kVelocity && !d.frozen) {
      if (d.started) d.setpoint += d.velocity * dt;
      d.started = true;
      d.target = d.setpoint;
    } else if (d.experiment != nullptr && !d.frozen) {
      d.elapsed += dt;
      if (d.mode == kEffortRamp) {
        d.effort = std::copysign(py_min(std::fabs(d.experiment->rate) * d.elapsed, d.max_effort), d.experiment->rate);
      } else if (d.mode == kExcite) {
        double out[1];
        call(kOpExcite, d.experiment->ref, 0, 0, d.elapsed, out);
        d.effort = out[0];
      }
    }
  }

  static bool observe_relay(Drive& d, double measured) {
    double low = d.experiment->level_low, high = d.experiment->level_high;
    double distance = measured - d.setpoint;
    if (d.effort == high && distance >= d.experiment->hysteresis) d.effort = low;
    else if (d.effort == low && distance <= -d.experiment->hysteresis) d.effort = high;
    else return false;
    d.switches += 1;
    return true;
  }

  void begin_wait(Run& run, const Step& step) {
    run.waiting = true;
    run.wait_start = run.time;
    for (auto& s : run.slots) if (s.timer != 0.0 || s.has_anchor || !s.wt.empty()) s.clear();
    if (step.kind == kDelay) run.wait_timeout = kInf;
    else if (step.has_timeout) run.wait_timeout = step.seconds;
    else run.wait_timeout = kTimeoutFactor * expected(run, step) + kTimeoutMarginS;
  }
  void end_wait(Run& run) { run.pc += 1; run.waiting = false; }

  double expected(Run& run, const Step& step) {
    double longest = 0.0;
    const Program& p = run.prog;
    for (int32_t k = 0; k < step.count; ++k) {
      const Pred& q = p.preds[step.first + k];
      if (q.kind == kElapsed) longest = py_max(longest, q.a);
      else if (q.kind == kFollowEnded) {
        for (int32_t o = 0; o < run.norder; ++o) {
          const Drive& d = run.drives[run.order[o]];
          if (d.mode != kFollow) continue;
          double out[1];
          call(kOpRemaining, d.follow, 0, 0, 0.0, out);
          longest = py_max(longest, out[0]);
        }
      }
      for (int32_t w = 0; w < q.wcount; ++w) {
        int32_t j = p.pool[q.wfirst + w];
        if (!run.has_drive[j]) continue;
        const Drive& d = run.drives[j];
        if (d.mode == kRamp && d.speed > 0.0) longest = py_max(longest, std::fabs(d.target - d.setpoint) / d.speed);
      }
    }
    return longest;
  }

  // ── Commands ─────────────────────────────────────────────────────────────────────────────────────────────────
  double start_of(Run& run, int32_t j, const double* view) {
    bool has = run.has_drive[j];
    bool inherited = !has && run.has_prev[j];
    const Drive* d = has ? &run.drives[j] : (run.has_prev[j] ? &run.prev[j] : nullptr);
    bool usable = d != nullptr && (d->settled() || (inherited && (d->mode == kRamp || d->mode == kVelocity)));
    if (usable && std::isfinite(d->setpoint) && std::fabs(d->setpoint - view[j]) < kStallLead) return d->setpoint;
    return view[j];
  }

  void apply(int32_t slot, const Step& step, double* view, int32_t* dn, double* dv, int32_t& nd) {
    Run& run = *runs_[slot];
    const Program& p = run.prog;
    if (step.reduce_kind != kNoReduce) {
      double out[1];
      int32_t j = step.reduce_joint;
      int32_t code = call(kOpReduce, slot, static_cast<int32_t>(run.pc), 0, view[j], out);
      if (failed_) return;
      if (code == 1) abort(run);
      else if (code == 2) define(run, slot, j, out[0], view, dn, dv, nd, kNan);
      if (run.status != kRunning) return;
    }
    for (int32_t k = 0; k < step.count; ++k) {
      const JC& c = p.jcs[step.first + k];
      if (c.mode == kFollow) continue;
      if (c.joint < 0) { for (int32_t j = 0; j < n_; ++j) apply_one(run, slot, j, c, view, dn, dv, nd); }
      else apply_one(run, slot, c.joint, c, view, dn, dv, nd);
    }
    for (int32_t g = 0; g < step.gcount; ++g) {
      const Group& group = p.groups[step.gfirst + g];
      double out[1];
      int32_t ref = call(kOpCreateFollow, slot, static_cast<int32_t>(run.pc), g, 0.0, out);
      if (failed_) return;
      for (int32_t k = 0; k < group.count; ++k) {
        Drive d = Drive::make(kFollow);
        d.follow = ref;
        run.set_drive(p.pool[group.first + k], d);
      }
    }
  }

  void apply_one(Run& run, int32_t slot, int32_t j, const JC& c, double* view, int32_t* dn, double* dv, int32_t& nd) {
    double ff = c.feedforward, cap = c.max_effort;
    double speed_limit = std::isnan(policy_max_speed_) ? kInf : policy_max_speed_;
    switch (c.mode) {
      case kLimp: case kStop: case kBrake: run.set_drive(j, Drive::make(c.mode)); break;
      case kHold: {
        double here = start_of(run, j, view);
        run.set_drive(j, Drive::make(kHold, here, here, 0.0, 0.0, 0.0, cap, ff, c.stiffness, c.damping));
        break;
      }
      case kPosition: case kMoveBy: {
        double start = start_of(run, j, view);
        double target = c.mode == kPosition ? c.position : start + c.distance;
        run.set_drive(j, Drive::make(kRamp, start, target, py_min(c.speed, speed_limit), 0.0, 0.0, cap, ff,
                                     c.stiffness, c.damping));
        break;
      }
      case kVelocity: {
        double start = start_of(run, j, view);
        Drive d = Drive::make(kVelocity, start, start, 0.0,
                              std::copysign(py_min(std::fabs(c.velocity), speed_limit), c.velocity), 0.0, cap, ff,
                              c.stiffness, c.damping);
        d.started = true;
        run.set_drive(j, d);
        break;
      }
      case kEffort: run.set_drive(j, Drive::make(kEffort, kNan, kNan, 0.0, 0.0, ff, cap)); break;
      case kEffortRamp: case kExcite: case kRelay: case kHeat: {
        double measured = view[j], effort = 0.0;
        if (c.mode == kEffortRamp) cap = std::isnan(cap) ? c.limit : py_min(c.limit, cap);
        else if (c.mode == kExcite) cap = std::isnan(cap) ? c.amplitude : py_min(c.amplitude, cap);
        else if (c.mode == kRelay) {
          effort = c.level_high;
          cap = std::isnan(cap) ? py_max(std::fabs(c.level_low), std::fabs(c.level_high)) : cap;
        }
        run.set_drive(j, Drive::make(c.mode, measured, measured, 0.0, 0.0, effort, cap, 0.0, kNan, kNan, &c));
        break;
      }
      case kDefine: define(run, slot, j, c.position, view, dn, dv, nd, cap); break;
      default: break;
    }
  }

  void define(Run& run, int32_t slot, int32_t j, double value, double* view, int32_t* dn, double* dv, int32_t& nd,
              double cap) {
    double shift = value - view[j];
    {
      bool found = false;
      for (int32_t k = 0; k < nd; ++k) if (dn[k] == j) { dv[k] = value; found = true; }
      if (!found) { dn[nd] = j; dv[nd++] = value; }
    }
    view[j] = value;
    if (!run.has_drive[j]) {
      const Drive* prev = run.has_prev[j] ? &run.prev[j] : nullptr;
      Drive d;
      if (prev != nullptr && (prev->mode == kHold || prev->mode == kRamp) && std::isfinite(prev->setpoint)) {
        d = Drive::make(kHold, prev->setpoint, prev->setpoint, 0.0, 0.0, 0.0, prev->max_effort, prev->feedforward,
                        prev->stiffness, prev->damping);
      } else {
        double here = value - shift;
        d = Drive::make(kHold, here, here, 0.0, 0.0, 0.0, cap);
      }
      run.set_drive(j, d);
    }
    Drive& d = run.drives[j];
    if (d.mode == kHold || d.mode == kRamp || d.mode == kVelocity || d.mode == kRelay) d.shift(shift);
    Effect e = effect(kEffShift, slot, j); e.x = shift; emit(e);
  }

  // ── Conditions ───────────────────────────────────────────────────────────────────────────────────────────────
  // 1 done, 2 fail (fail index, mask), 0 keep waiting
  int32_t evaluate(Run& run, const Step& step, const double* view, double dt, int32_t& fail, int64_t& mask) {
    const Program& p = run.prog;
    bool all = true, any = false;
    for (int32_t k = 0; k < step.count; ++k) {
      bool h = holds(run, p.preds[step.first + k], view, dt, false);
      if (failed_) return 0;
      all = all && h; any = any || h;
    }
    if (step.mode_any ? any : all) return 1;
    for (int32_t k = 0; k < step.fcount; ++k) {
      const Pred& q = p.preds[step.ffirst + k];
      if (q.kind == kTrackingError) {
        int64_t m = tracking_faults(run, q, view);
        if (m != 0) { fail = k; mask = m; return 2; }
      } else if (holds(run, q, view, dt, true)) { fail = k; mask = 0; return 2; }
      if (failed_) return 0;
    }
    return 0;
  }

  bool dwelt(Run& run, int32_t slot, bool ok, double dt, double dwell) {
    Slot& s = run.slots[slot];
    s.timer = ok ? s.timer + dt : 0.0;
    return s.timer + 1e-9 >= dwell;
  }

  bool holds(Run& run, const Pred& q, const double* view, double dt, bool guard) {
    const Program& p = run.prog;
    switch (q.kind) {
      case kElapsed: return run.time - run.wait_start + 1e-9 >= q.a;
      case kReached: {
        bool ok = true;
        for (int32_t k = 0; k < q.jcount; ++k) {
          int32_t j = p.pool[q.jfirst + 2 * k], slot = p.pool[q.jfirst + 2 * k + 1];
          const Drive& d = run.drives[j];
          bool here = run.has_drive[j] && d.setpoint == d.target && std::fabs(view[j] - d.target) <= q.a &&
                      std::fabs(velocity_[j]) <= q.b;
          ok = dwelt(run, slot, here, dt, q.c) && ok;
        }
        return ok;
      }
      case kSettled: {
        bool ok = true;
        for (int32_t k = 0; k < q.jcount; ++k) {
          int32_t j = p.pool[q.jfirst + 2 * k], slot = p.pool[q.jfirst + 2 * k + 1];
          bool here;
          if (q.measure == 1) here = spread_settled(run.slots[slot], run.time, view[j], q.c, q.b * q.c);
          else here = dwelt(run, slot, std::fabs(velocity_[j]) <= q.b, dt, q.c);
          ok = here && ok;
        }
        return ok;
      }
      case kInCollision: {
        if (detector_) {
          bool touching = contact(q.joint);
          if (guard) return touching;
          return dwelt(run, q.slot, still(run, q.slot, view[q.joint], touching), dt, kStallDwell);
        }
        if (q.has_effort) return effort_stall(run, q.slot, q.joint, q.a, kStallSpeed, kStallDwell, dt);
        return lead_stall(run, q.slot, q.joint, kStallLead, kStallSpeed, kStallDwell, view, dt);
      }
      case kStallP: return lead_stall(run, q.slot, q.joint, q.a, q.b, q.c, view, dt);
      case kEffortStall: return effort_stall(run, q.slot, q.joint, q.a, q.b, q.c, dt);
      case kTravelEnd: {
        const Drive& d = run.drives[q.joint];
        bool at_end = run.has_drive[q.joint] && d.mode == kRamp && d.setpoint == d.target;
        return dwelt(run, q.slot, still(run, q.slot, view[q.joint], at_end), dt, kStallDwell);
      }
      case kFollowEnded: {
        int32_t refs[kMaxNames]; int32_t joint_of[kMaxNames]; int32_t nrefs = 0;
        for (int32_t o = 0; o < run.norder; ++o) {
          const Drive& d = run.drives[run.order[o]];
          if (d.mode != kFollow) continue;
          bool dup = false;
          for (int32_t k = 0; k < nrefs; ++k) if (refs[k] == d.follow) dup = true;
          if (!dup) { joint_of[nrefs] = run.order[o]; refs[nrefs++] = d.follow; }
        }
        if (nrefs == 0) return false;
        for (int32_t k = 0; k < nrefs; ++k) {
          double out[1];
          if (call(kOpEnded, refs[k], 0, 0, 0.0, out) != 1) return false;
          // the follow's column: every joint whose drive holds this follow (its group), with its last position
          for (int32_t o = 0; o < n_; ++o) {
            double last[1];
            int32_t in_column = call(kOpPoint, refs[k], o, 1, 0.0, last);  // c = 1: "last position of o, if in column"
            if (in_column == 1 && !(std::fabs(view[o] - last[0]) <= q.a)) return false;
          }
        }
        (void)joint_of;
        return true;
      }
      case kRelaySwitches: {
        const Drive& d = run.drives[q.joint];
        return run.has_drive[q.joint] && d.mode == kRelay && d.switches >= q.n;
      }
      case kDrift: {
        double here = view[q.joint];
        if (!std::isfinite(here)) return false;
        Slot& s = run.slots[q.slot];
        if (!s.has_anchor) { s.has_anchor = true; s.anchor = here; }
        return std::fabs(here - s.anchor) > q.a;
      }
      case kTrackingError: return tracking_faults(run, q, view) != 0;
      case kRinging: return ringing(run, q, view);
      case kAbove: case kBelow: {
        const TickIn& in = *in_;
        const double* samples = q.channel == kTemperatureC ? in.temperature : q.channel == kVoltageC ? in.voltage : in.effort;
        if (samples == nullptr) return false;
        double value = samples[in.state_of_name[q.joint]];
        if (!std::isfinite(value)) return false;
        return q.kind == kAbove ? value > q.a : value < q.a;
      }
      default: return false;
    }
  }

  bool contact(int32_t joint) {
    double out[1];
    return call(kOpContact, joint, 0, 0, 0.0, out) == 1;
  }

  static bool spread_settled(Slot& w, double time, double position, double dwell, double limit) {
    if (!std::isfinite(position)) { w.wt.clear(); w.wq.clear(); w.side.clear(); w.head = 0; return false; }
    w.compact();
    w.wt.push_back(time); w.wq.push_back(position);
    while (w.size() > 1 && time - w.wt[w.head + 1] + 1e-9 >= dwell) w.popleft();
    if (time - w.wt[w.head] + 1e-9 < dwell) return false;
    double hi = w.wq[w.head], lo = w.wq[w.head];
    for (size_t i = w.head + 1; i < w.wt.size(); ++i) { hi = py_max(hi, w.wq[i]); lo = py_min(lo, w.wq[i]); }
    return hi - lo <= limit + 1e-12;
  }

  double position_error(Run& run, int32_t j, const double* view) {
    if (!run.has_drive[j]) return kNan;
    const Drive& d = run.drives[j];
    if (d.mode == kHold || d.mode == kRamp || d.mode == kVelocity) return view[j] - d.setpoint;
    if (d.mode != kFollow) return kNan;
    double out[1];
    call(kOpPoint, d.follow, j, 0, 0.0, out);
    return view[j] - out[0];
  }

  int64_t tracking_faults(Run& run, const Pred& q, const double* view) {
    const Program& p = run.prog;
    int64_t faults = 0;
    for (int32_t k = 0; k < q.jcount; ++k) {
      int32_t j = p.pool[q.jfirst + 2 * k], slot = p.pool[q.jfirst + 2 * k + 1];
      double error = position_error(run, j, view);
      Slot& s = run.slots[slot];
      if (!std::isfinite(error) || std::fabs(error) <= q.a) { s.has_anchor = false; continue; }
      if (!s.has_anchor) { s.has_anchor = true; s.anchor = run.time; }
      if (run.time - s.anchor + 1e-9 >= q.c) faults |= (int64_t(1) << k);
    }
    return faults;
  }

  bool ringing(Run& run, const Pred& q, const double* view) {
    Slot& h = run.slots[q.slot];
    while (h.size() > 0 && run.time - h.wt[h.head] > q.c + 1e-9) h.popleft();
    double error = position_error(run, q.joint, view);
    if (!std::isfinite(error)) { h.wt.clear(); h.wq.clear(); h.side.clear(); h.head = 0; return false; }
    if (std::fabs(error) > q.a) {
      int32_t side = error > 0 ? 1 : -1;
      if (h.size() > 0 && h.side.back() == side) h.wt.back() = run.time;
      else { h.compact(); h.wt.push_back(run.time); h.wq.push_back(0.0); h.side.push_back(side); }
    }
    return static_cast<int64_t>(h.size()) > 2 * static_cast<int64_t>(q.n);
  }

  bool still(Run& run, int32_t slot, double here, bool ok) {
    Slot& s = run.slots[slot];
    bool st = s.has_anchor && std::fabs(here - s.anchor) <= kStallSpeed * kStallDwell;
    if (!(ok && st)) { s.has_anchor = true; s.anchor = here; }
    return ok && st;
  }

  bool lead_stall(Run& run, int32_t slot, int32_t j, double lead_rule, double speed, double dwell, const double* view,
                  double dt) {
    if (!run.has_drive[j]) return false;
    const Drive& d = run.drives[j];
    if (d.mode != kRamp && d.mode != kVelocity) return false;
    double lead = d.direction * (d.setpoint - view[j]);
    return dwelt(run, slot, lead > lead_rule && std::fabs(velocity_[j]) < speed, dt, dwell);
  }

  bool effort_stall(Run& run, int32_t slot, int32_t j, double threshold, double speed, double dwell, double dt) {
    if (!run.has_drive[j] || !has_effort_[j]) return false;
    const Drive& d = run.drives[j];
    if (d.mode != kRamp && d.mode != kVelocity) return false;
    bool pushing = d.direction * effort_[j] > threshold;
    return dwelt(run, slot, pushing && std::fabs(velocity_[j]) < speed, dt, dwell);
  }

  void guard(int32_t slot) {
    Run& run = *runs_[slot];
    double sequence_limit = run.max_speed, policy_limit = policy_max_speed_;
    if ((std::isnan(sequence_limit) && std::isnan(policy_limit)) || run.status != kRunning) return;
    const TickIn& in = *in_;
    for (int32_t o = 0; o < run.norder; ++o) {
      int32_t j = run.order[o];
      const Drive& d = run.drives[j];
      if (d.mode == kLimp || d.mode == kStop || d.mode == kBrake) continue;
      int32_t i = in.state_of_name[j];
      double speed = in.velocity[i];
      bool pushing = in.effort == nullptr || in.effort[i] * speed > 0.0;
      bool policy_trip = !std::isnan(policy_limit) && std::fabs(speed) > policy_limit;
      double limit = policy_trip ? policy_limit : sequence_limit;
      if (std::isnan(limit) || std::fabs(speed) <= limit || !pushing) continue;
      if (policy_trip || run.guard_abort) {
        abort(run);
        Effect e = effect(kEffGuard, slot, j); e.a = 1; e.x = limit; e.y = speed; e.z = run.time; emit(e);
        return;
      }
      if (!run.guarded[j]) {
        run.guarded[j] = true;
        Effect e = effect(kEffGuard, slot, j); e.a = 0; e.x = limit; e.y = speed; e.z = run.time; emit(e);
      }
    }
  }

  // ── the wire (_wire) ─────────────────────────────────────────────────────────────────────────────────────────
  void wire_of(Run& run, const Drive& d, double* o) {
    if (d.mode == kFollow) { double out[6]; call(kOpWire, d.follow, 0, current_joint_, 0.0, out); std::memcpy(o, out, sizeof(out)); return; }
    if (d.mode == kEffort || d.mode == kEffortRamp || d.mode == kExcite || d.mode == kRelay) {
      double cap = std::isnan(d.max_effort) ? std::fabs(d.effort) : d.max_effort;
      double effort = d.mode == kEffort ? d.effort : std::copysign(py_min(std::fabs(d.effort), cap), d.effort);
      o[0] = kNan; o[1] = 0.0; o[2] = effort; o[3] = cap; o[4] = 0.0; o[5] = 0.0; return;
    }
    if (d.mode == kHold || d.mode == kRamp) {
      o[0] = d.setpoint; o[1] = 0.0; o[2] = d.feedforward; o[3] = d.max_effort; o[4] = d.stiffness; o[5] = d.damping; return;
    }
    if (d.mode == kVelocity) {
      o[0] = d.setpoint; o[1] = d.frozen ? 0.0 : d.velocity; o[2] = d.feedforward; o[3] = d.max_effort;
      o[4] = d.stiffness; o[5] = d.damping; return;
    }
    (void)run;
    o[0] = kNan; o[1] = 0.0; o[2] = 0.0; o[3] = 0.0; o[4] = kNan; o[5] = kNan;
  }

  void wire(const TickIn& in, const bool* clearing, TickOut& out) {
    out.explicit_gains = 0; out.any_heat = 0;
    for (int32_t j = 0; j < n_; ++j) {
      const Writer& w = writer_[j];
      double* vals[6] = {&out.position[j], &out.velocity[j], &out.feedforward[j], &out.max_effort[j],
                         &out.stiffness[j], &out.damping[j]};
      out.position[j] = kNan; out.velocity[j] = 0.0; out.max_effort[j] = 0.0; out.feedforward[j] = 0.0;
      out.stiffness[j] = kNan; out.damping[j] = kNan; out.heat[j] = kNan;
      int32_t mode = 0;
      out.writer_kind[j] = w.kind; out.writer_run[j] = w.run; out.has_drive[j] = 0; out.latched_mode[j] = w.mode;
      out.run_id[j] = -1;
      if (w.kind == kRun) {
        Run& run = *runs_[w.run];
        out.run_id[j] = run.id;
        if (run.has_drive[j]) {
          const Drive& d = run.drives[j];
          double o[6];
          current_joint_ = j;
          wire_of(run, d, o);
          if (d.mode == kFollow) {  // Python reads (position, velocity, feedforward, max_effort, stiffness, damping)
            out.position[j] = o[0]; out.velocity[j] = o[1]; out.feedforward[j] = o[2]; out.max_effort[j] = o[3];
            out.stiffness[j] = o[4]; out.damping[j] = o[5];
          } else {
            out.position[j] = o[0]; out.velocity[j] = o[1]; out.feedforward[j] = o[2]; out.max_effort[j] = o[3];
            out.stiffness[j] = o[4]; out.damping[j] = o[5];
          }
          mode = d.mode == kHeat ? 1 : d.mode == kStop ? 1 : d.mode == kBrake ? 2 : 0;
          if (d.mode == kHeat && !clearing[j]) { out.heat[j] = d.experiment->d_axis_current; out.any_heat = 1; }
          out.has_drive[j] = 1; out.drive_mode[j] = d.mode; out.drive_frozen[j] = d.frozen; out.drive_follow[j] = d.follow;
          out.drive_ref[j] = d.experiment == nullptr ? -1 : d.experiment->ref;
          out.drive_setpoint[j] = d.setpoint; out.drive_target[j] = d.target; out.drive_speed[j] = d.speed;
          out.drive_velocity[j] = d.velocity; out.drive_effort[j] = d.effort;
        }
      } else if (w.kind == kSent) {
        out.position[j] = w.position; out.velocity[j] = w.velocity; out.feedforward[j] = w.feedforward;
        out.max_effort[j] = w.max_effort; out.stiffness[j] = w.stiffness; out.damping[j] = w.damping;
        mode = w.mode;
      } else if (w.kind == kHeld) {
        out.position[j] = w.position; out.max_effort[j] = w.max_effort; out.feedforward[j] = w.feedforward;
        out.stiffness[j] = w.stiffness; out.damping[j] = w.damping;
      } else if (w.kind == kLatched) {
        mode = w.mode == kLimp ? 0 : w.mode == kStop ? 1 : w.mode == kBrake ? 2 : 0;
      } else if (w.kind == kFaultSlack) {
        int32_t slack = in.board[j] == kBoardFault ? kStop : w.mode;
        mode = slack == kStop ? 1 : 2;
      }
      out.clearing[j] = clearing[j];
      out.pre_mode[j] = mode;
      if (clearing[j] && mode != 1) mode = 1;
      out.servo_mode[j] = mode;
      (void)vals;
      if (!std::isnan(out.stiffness[j]) || !std::isnan(out.damping[j])) out.explicit_gains = 1;
    }
  }

  int32_t n_;
  int32_t slack_[kMaxNames];
  int32_t on_abort_[kMaxNames];
  double policy_max_speed_;
  Effect* effects_;
  int64_t* n_effects_;
  int32_t capacity_;
  Callback cb_;

 public:
  bool detector_ = false;

 private:
  std::vector<std::unique_ptr<Run>> runs_;
  std::vector<int32_t> running_;
  std::vector<PendingEnd> pending_end_;
  Writer writer_[kMaxNames];
  double time_ = 0.0;
  int64_t ticks_ = 0;
  bool clearing_has_[kMaxNames] = {};
  int64_t clearing_sent_[kMaxNames] = {};
  double measured_[kMaxNames], velocity_[kMaxNames], effort_[kMaxNames];
  bool has_effort_[kMaxNames] = {};
  const TickIn* in_ = nullptr;
  bool failed_ = false;
  bool contacts_asked_ = false;
  int32_t current_joint_ = 0;
};

}  // namespace jcc
}  // namespace robot_msgs
