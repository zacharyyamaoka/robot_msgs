// The C ABI of robot_msgs::jcc::Controller for the ctypes adapter (src/robot_msgs/control/joint_command_controller_cpp.py).
#include "robot_msgs/joint_command_controller.hpp"

using namespace robot_msgs::jcc;

extern "C" {

int rm_jcc_abi(void) { return 1; }
int rm_jcc_sizes(int* out) {
  out[0] = sizeof(JC); out[1] = sizeof(Pred); out[2] = sizeof(Rec); out[3] = sizeof(Step); out[4] = sizeof(Group);
  out[5] = sizeof(Effect); out[6] = sizeof(TickOut); out[7] = kMaxNames;
  return 8;
}

void* rm_jcc_create(int n, const int32_t* slack, const int32_t* on_abort, double policy_max_speed, Effect* effects,
                    int64_t* n_effects, int capacity, Callback cb, int detector) {
  auto* c = new Controller(n, slack, on_abort, policy_max_speed, effects, n_effects, capacity, cb);
  c->detector_ = detector != 0;
  return c;
}

void rm_jcc_destroy(void* h) { delete static_cast<Controller*>(h); }

int rm_jcc_new_slot(void* h) { return static_cast<Controller*>(h)->new_slot(); }

void rm_jcc_load(void* h, int slot, int64_t id, const Step* steps, int nsteps, const JC* jcs, int njcs, const Pred* preds,
                 int npreds, const Rec* recs, int nrecs, const Group* groups, int ngroups, const int32_t* pool,
                 int npool, int nslots, const int32_t* joints, int njoints, double max_speed, int guard_abort) {
  Run& run = static_cast<Controller*>(h)->run(slot);
  run.id = id;
  run.prog.steps.assign(steps, steps + nsteps);
  run.prog.jcs.assign(jcs, jcs + njcs);
  run.prog.preds.assign(preds, preds + npreds);
  run.prog.recs.assign(recs, recs + nrecs);
  run.prog.groups.assign(groups, groups + ngroups);
  run.prog.pool.assign(pool, pool + npool);
  run.prog.nslots = nslots;
  run.joints.assign(joints, joints + njoints);
  for (int k = 0; k < njoints; ++k) run.claims[joints[k]] = true;
  run.max_speed = max_speed;
  run.guard_abort = guard_abort != 0;
}

void rm_jcc_submit(void* h, int slot) { static_cast<Controller*>(h)->submit(slot); }

void rm_jcc_stop(void* h, const uint8_t* named) {
  bool mask[kMaxNames] = {};
  for (int j = 0; j < kMaxNames; ++j) mask[j] = named[j] != 0;
  static_cast<Controller*>(h)->stop(mask);
}

void rm_jcc_send(void* h, int j, double position, double velocity, double feedforward, double max_effort,
                 double stiffness, double damping, int mode) {
  static_cast<Controller*>(h)->send(j, position, velocity, feedforward, max_effort, stiffness, damping, mode);
}

int rm_jcc_running(void* h) { return static_cast<Controller*>(h)->running_count(); }
int rm_jcc_claimed(void* h, int j) { return static_cast<Controller*>(h)->claimed(j) ? 1 : 0; }

int rm_jcc_tick(void* h, int n_state, const double* position, const double* velocity, const double* effort,
                const double* temperature, const double* voltage, const int64_t* fault, const int32_t* state_of_name,
                const int32_t* name_of_state, const int32_t* board, double stamp, int n_names, double dt, TickOut* out) {
  TickIn in;
  in.n_state = n_state; in.position = position; in.velocity = velocity; in.effort = effort;
  in.temperature = temperature; in.voltage = voltage; in.fault = fault; in.state_of_name = state_of_name;
  in.name_of_state = name_of_state; in.board = board; in.stamp = stamp; in.n_names = n_names;
  return static_cast<Controller*>(h)->tick(in, dt, *out);
}

}  // extern "C"
