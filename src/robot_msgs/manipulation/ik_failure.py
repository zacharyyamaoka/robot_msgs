"""IKFailure — why an inverse-kinematics solution fails; IKCheckResult — one check's verdict on one.

MoveIt has one IK code (``MoveItErrorCodes.NO_IK_SOLUTION = -31``); KDL, Drake, cuRobo and OMPL each
say *that* a solve failed in their own words, never *which* kinematic rule broke. This enum is the
union, so every IK in the stack reports the same names (the prior-art table is in the member docs
and in docs/DESIGN.md *IK and planning failures*).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

from robot_msgs._core import Msg, set_field


class IKFailure(enum.StrEnum):
    """The kind of failure an IK check guards against. A `StrEnum`: it is its own JSON value.

    | member | the solution fails because | prior art |
    |---|---|---|
    | `UNREACHABLE` | no pose of the arm puts the tool on the target (outside the workspace) | MoveIt NO_IK_SOLUTION, cuRobo IK_FAIL, Drake kInfeasibleConstraints, OMPL INFEASIBLE |
    | `LINKAGE_NON_CLOSURE` | the serial chain reaches, but a closed loop (a parallel linkage) cannot close in the assembly mode it is built in | none: Gosselin & Angeles 1990 (assembly modes) |
    | `NEAR_SINGULARITY` | a singularity measure is under its threshold: serial (manipulability, Jacobian condition number), parallel type I (inverse) or type II (direct) | KDL E_DEGRADED, MoveIt Servo HALT_FOR_SINGULARITY; Yoshikawa 1985, Salisbury & Craig 1982, Gosselin & Angeles 1990 |
    | `JOINT_LIMITS` | a joint (or a joint-space region) is outside its limit | cuRobo INVALID_START_STATE_JOINT_LIMITS, KDL ChainIkSolverPos_NR_JL |
    | `TORQUE_LIMITS` | holding the pose against gravity needs more torque than a joint's limit | none as an IK code: a static check (Drake's torque constraints fail as kInfeasibleConstraints) |
    | `SELF_COLLISION` | two links of the robot touch | cuRobo INVALID_START_STATE_SELF_COLLISION |
    | `SCENE_COLLISION` | the robot touches the scene (a CollisionScene element, the floor, a keep-out) | MoveIt GOAL_IN_COLLISION, cuRobo INVALID_START_STATE_WORLD_COLLISION |
    | `COLLISION` | the robot is in collision, and the checker does not say with what (self or scene) | MoveIt GOAL_IN_COLLISION |
    | `CONSTRAINT_VIOLATED` | an extra task constraint fails (orientation tolerance, a path constraint) | MoveIt GOAL_CONSTRAINTS_VIOLATED, Drake kInfeasibleConstraints |
    | `NO_CONVERGENCE` | an iterative solver stopped short (iteration cap, residual) | KDL E_NO_CONVERGE / E_MAX_ITERATIONS_EXCEEDED, Drake kIterationLimit |
    | `FK_MISMATCH` | the solver said OK, but FK of its joints does not land back on the target (the round trip) | none as a code: MoveIt's kinematics plugins re-run FK to validate and report NO_IK_SOLUTION |
    | `TIMED_OUT` | the solver ran out of wall-clock time | MoveIt TIMED_OUT, TRAC-IK's timeout |
    | `NUMERICAL_ERROR` | NaN, a failed SVD, a degenerate frame | KDL E_UNDEFINED / E_SVD_FAILED, Drake kSolverSpecificError |
    | `INVALID_INPUT` | the request itself is malformed (sizes, unknown joint or link, NaN target) | KDL E_SIZE_MISMATCH, Drake kInvalidInput, MoveIt INVALID_GROUP_NAME / INVALID_LINK_NAME |
    | `FAILURE` | unclassified | MoveIt FAILURE, OMPL UNKNOWN |

    WHY `TORQUE_LIMITS`, `COLLISION` and `FK_MISMATCH` (0.23, Zach 2026-12-06: "use the standard set of enum
    types, defined in robot_msgs - don't hand-roll"): robot_reach re-checks every IK claim and reports these three;
    they are members here so its storage codes alias this enum 1:1 instead of keeping a second vocabulary.

    WHY its own enum (Zach, 2026-12-01: "shouldn't we already have the IK enum that tells me what
    these different types of failures are?"): an IK that returns every branch labels each with the
    checks it fails; a viewer, a planner and a log then read one vocabulary, whatever the robot.
    """

    UNREACHABLE = "unreachable"
    LINKAGE_NON_CLOSURE = "linkage_non_closure"
    NEAR_SINGULARITY = "near_singularity"
    JOINT_LIMITS = "joint_limits"
    TORQUE_LIMITS = "torque_limits"
    SELF_COLLISION = "self_collision"
    SCENE_COLLISION = "scene_collision"
    COLLISION = "collision"
    CONSTRAINT_VIOLATED = "constraint_violated"
    NO_CONVERGENCE = "no_convergence"
    FK_MISMATCH = "fk_mismatch"
    TIMED_OUT = "timed_out"
    NUMERICAL_ERROR = "numerical_error"
    INVALID_INPUT = "invalid_input"
    FAILURE = "failure"

    @property
    def title(self) -> str:
        return _IK_DOC[self][0]

    @property
    def kind(self) -> str:
        """``geometry`` | ``limits`` | ``collision`` | ``constraint`` | ``solver`` | ``request``."""
        return _IK_DOC[self][1]

    @property
    def doc(self) -> str:
        """What the failure means, in plain words (a viewer's tooltip)."""
        return _IK_DOC[self][2]

    @property
    def moveit(self) -> tuple[str, int]:
        """The MoveItErrorCodes name and value a ROS bridge reports it as."""
        return _IK_MOVEIT[self]


_IK_DOC: dict[IKFailure, tuple[str, str, str]] = {
    IKFailure.UNREACHABLE: (
        "Reachable",
        "geometry",
        "A pose of the arm puts the tool on the target: the target is inside the workspace. "
        "Margin: how far out (m, negative).",
    ),
    IKFailure.LINKAGE_NON_CLOSURE: (
        "Linkage closes",
        "geometry",
        "The serial chain reaches the target, and every closed loop (a parallel linkage's passive "
        "chain) closes there in the assembly mode it is built in. Fails where no closure exists or "
        "only the other assembly (the mirrored linkage) closes - a parallel robot cannot change "
        "assembly mode without disassembly (Gosselin & Angeles 1990).",
    ),
    IKFailure.NEAR_SINGULARITY: (
        "Away from singularities",
        "geometry",
        "Every singularity measure is above its threshold: a serial chain's inverse condition "
        "number or manipulability (Salisbury & Craig 1982; Yoshikawa 1985), a parallel linkage's "
        "type I (inverse: the output loses a direction) and type II (direct: the passive joints "
        "gain one, holding torque diverges) distances (Gosselin & Angeles 1990). Margin: the worst "
        "measure less its threshold.",
    ),
    IKFailure.JOINT_LIMITS: (
        "Joint limits",
        "limits",
        "Every joint inside its limits (and any joint-space region the robot must stay in). "
        "Joints: the offenders. Margin: the nearest bound's distance (negative outside).",
    ),
    IKFailure.TORQUE_LIMITS: (
        "Torque limits",
        "limits",
        "Holding the pose against gravity (static torque) stays inside every joint's torque limit. "
        "Joints: the offenders. Margin: the smallest headroom (N·m, negative over).",
    ),
    IKFailure.SELF_COLLISION: (
        "Self-collision",
        "collision",
        "No two links of the robot touch (pairs the AllowedCollisionMatrix allows are skipped). "
        "Pairs: the links that touch.",
    ),
    IKFailure.SCENE_COLLISION: (
        "Scene collision",
        "collision",
        "The robot clears everything in the scene by its margin (CollisionScene elements, the "
        "floor, keep-outs). Pairs: robot link / scene element.",
    ),
    IKFailure.COLLISION: (
        "Collision",
        "collision",
        "The robot touches something, and the checker does not say whether it is itself or the "
        "scene (a plain bool collision check). Prefer SELF_COLLISION / SCENE_COLLISION when known.",
    ),
    IKFailure.CONSTRAINT_VIOLATED: (
        "Constraints",
        "constraint",
        "Every extra task constraint holds (an orientation tolerance, a path constraint).",
    ),
    IKFailure.NO_CONVERGENCE: (
        "Converged",
        "solver",
        "An iterative solver reached its tolerance before its iteration cap.",
    ),
    IKFailure.FK_MISMATCH: (
        "FK round trip",
        "solver",
        "Forward kinematics of the solver's joints lands back on the target within tolerance: a "
        "solver that says OK at the wrong pose is not believed. Margin: the position error (m).",
    ),
    IKFailure.TIMED_OUT: (
        "Time budget",
        "solver",
        "The solver finished inside its wall-clock budget.",
    ),
    IKFailure.NUMERICAL_ERROR: (
        "Numerics",
        "solver",
        "No NaN, failed decomposition (SVD) or degenerate frame in the solve.",
    ),
    IKFailure.INVALID_INPUT: (
        "Valid request",
        "request",
        "The request is well formed: sizes match, joints and links exist, the target is finite.",
    ),
    IKFailure.FAILURE: ("Failure", "solver", "Unclassified failure."),
}

_IK_MOVEIT: dict[IKFailure, tuple[str, int]] = {
    IKFailure.SCENE_COLLISION: ("GOAL_IN_COLLISION", -12),
    IKFailure.SELF_COLLISION: ("GOAL_IN_COLLISION", -12),
    IKFailure.COLLISION: ("GOAL_IN_COLLISION", -12),
    IKFailure.CONSTRAINT_VIOLATED: ("GOAL_CONSTRAINTS_VIOLATED", -14),
    IKFailure.TIMED_OUT: ("TIMED_OUT", -6),
    IKFailure.INVALID_INPUT: ("INVALID_ROBOT_STATE", -17),
    IKFailure.FAILURE: ("FAILURE", 99999),
}
for _member in IKFailure:
    _IK_MOVEIT.setdefault(_member, ("NO_IK_SOLUTION", -31))

IK_FAILURES: tuple[str, ...] = tuple(member.value for member in IKFailure)


def _ok(owner: str, value: object) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{owner}.ok must be True, False or None, got {value!r}")
    return value


def _float_or_nan(owner: str, name: str, value: float) -> float:
    value = float(value)
    if math.isinf(value) and name != "threshold":
        raise ValueError(f"{owner}.{name} must be finite or NaN (not judged), got {value!r}")
    return value


def _pairs(owner: str, value) -> tuple[tuple[str, str], ...]:
    out = []
    for pair in value:
        pair = tuple(str(name) for name in pair)
        if len(pair) != 2:
            raise ValueError(f"{owner}.pairs holds (a, b) pairs, got {pair!r}")
        out.append(pair)
    return tuple(out)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class IKCheckResult(Msg):
    """One check's verdict on one IK solution.

    - `failure`: the check, by the failure it guards against (`IKFailure`).
    - `ok`: passed (``True``), failed (``False``) or not judged (``None``: no pose to judge).
    - `margin`: the distance to the check's threshold in `unit`, negative past it; NaN where the
      check has no scalar distance. `threshold`: the limit it was judged against, in `unit`.
    - `joints`: the joints that fail it (joint limits; a singularity's joints);
      `pairs`: the (link, link) or (link, scene element) pairs that touch.
    - `message`: why, in words (a viewer's line, a log's).

    WHY a record, not a bool (Zach, 2026-12-01): an IK that returns every solution labels each with
    every check, and the viewer highlights the offending joints and pairs and shows the margin.
    """

    failure: IKFailure
    ok: bool | None
    margin: float = math.nan
    threshold: float = math.nan
    unit: str = ""
    joints: tuple[str, ...] = ()
    pairs: tuple[tuple[str, str], ...] = ()
    message: str = ""

    def __post_init__(self) -> None:
        try:
            set_field(self, "failure", IKFailure(self.failure))
        except ValueError:
            raise ValueError(
                f"IKCheckResult.failure must be one of {IK_FAILURES}, got {self.failure!r}"
            ) from None
        set_field(self, "ok", _ok("IKCheckResult", self.ok))
        set_field(self, "margin", _float_or_nan("IKCheckResult", "margin", self.margin))
        set_field(self, "threshold", _float_or_nan("IKCheckResult", "threshold", self.threshold))
        set_field(self, "unit", str(self.unit))
        set_field(self, "joints", tuple(str(name) for name in self.joints))
        set_field(self, "pairs", _pairs("IKCheckResult", self.pairs))
        set_field(self, "message", str(self.message))

    @property
    def failed(self) -> bool:
        return self.ok is False

    @property
    def judged(self) -> bool:
        return self.ok is not None
