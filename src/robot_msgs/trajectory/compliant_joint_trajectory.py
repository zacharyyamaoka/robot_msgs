"""CompliantJointTrajectory — a plain `JointTrajectory` plus per-point, per-joint gains.

Zach, 2026-12-02: *"we can have JointTrajectory Type that aloows for these stiffness information
to be added. That bigger type of message we can always reduce to the normal joint trajectory one."*

- `trajectory` is the nominal path; `nominal()` returns it untouched, so the basic JTC can run
  any compliant plan open-loop (and ignores the gains).
- `stiffness` (N·m/rad), `damping` (N·m·s/rad) and `max_effort` (N·m) are optional `(N, J)`
  columns in the trajectory's sample and joint order: the three per-servo fields of
  `ServoCommand`, planned ahead. `gains_at(t)` samples them for a controller to send.
- `tool_stiffness` (N/m, `(N, 3)`) along the axes of `tool_frame`, and `damping_ratio`, are the
  planner's intent; `resolve()` turns them into the per-joint columns at plan time.

None and NaN mean what they mean in `ServoCommand`: a `None` column is the board's configured
value for every joint at every sample; a NaN cell is that joint's board default at that sample.
Every other cell is finite and >= 0 (no +inf: an uncapped joint is NaN).

WHY a wrapper, not a subclass or `channels` (as `ConditionalJointTrajectory`): a subclass passes
every ``isinstance(x, JointTrajectory)`` check, so a plain JTC handed the richer type would
silently drop its gains; the controllers' samplers ignore `channels`, the same silent drop.
Imports no robot model: the caller's Jacobian and inertia come in as functions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from robot_msgs._core import Msg, frozen_array, optional_array, set_field, short_repr
from robot_msgs.std import Header
from robot_msgs.std.header import default_header
from robot_msgs.trajectory.joint_trajectory import JointTrajectory
from robot_msgs.trajectory.trajectory import Extrapolation

_COLUMNS = ("stiffness", "damping", "max_effort")


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class CompliantJointTrajectory(Msg):
    """A `JointTrajectory` with per-point, per-joint stiffness, damping and max_effort.

    `nominal()` is the plain path; `gains_at(t)` the gains a controller sends at `t`;
    `resolve(jacobian, ...)` fills the columns from the tool-level intent.
    """

    trajectory: JointTrajectory
    stiffness: np.ndarray | None = None
    damping: np.ndarray | None = None
    max_effort: np.ndarray | None = None
    tool_stiffness: np.ndarray | None = None
    tool_frame: str | None = None
    damping_ratio: float | None = None
    header: Header = field(default_factory=default_header)

    def __post_init__(self) -> None:
        if not isinstance(self.trajectory, JointTrajectory):
            raise TypeError(
                "CompliantJointTrajectory.trajectory must be a JointTrajectory, "
                f"got {type(self.trajectory).__name__}"
            )
        samples, joints = len(self.trajectory), len(self.trajectory.joint_names)
        for name in _COLUMNS:
            column = optional_array(getattr(self, name))
            if column is not None:
                if column.shape != (samples, joints):
                    raise ValueError(
                        f"{name} must be (samples, joints) = ({samples}, {joints}), "
                        f"got {column.shape}"
                    )
                # WHY +inf is refused: an uncapped joint is NaN (ServoCommand's 0.8 rule)
                if (np.isinf(column) | (column < 0.0)).any():
                    raise ValueError(f"{name} cells must be finite and >= 0, or NaN for the board default")
            set_field(self, name, column)

        tool_stiffness = optional_array(self.tool_stiffness)
        if tool_stiffness is not None:
            if tool_stiffness.shape != (samples, 3):
                raise ValueError(
                    f"tool_stiffness must be (samples, 3) = ({samples}, 3), got {tool_stiffness.shape}"
                )
            if not (np.isfinite(tool_stiffness).all() and (tool_stiffness >= 0.0).all()):
                raise ValueError("tool_stiffness must be finite and >= 0 (N/m)")
        set_field(self, "tool_stiffness", tool_stiffness)
        if tool_stiffness is not None and not self.tool_frame:
            raise ValueError("tool_frame must name the frame whose axes tool_stiffness is along")
        if tool_stiffness is None and self.tool_frame:
            raise ValueError("tool_frame is set but there is no tool_stiffness in it")
        set_field(self, "tool_frame", None if self.tool_frame is None else str(self.tool_frame))

        if self.damping_ratio is not None:
            ratio = float(self.damping_ratio)
            if not (np.isfinite(ratio) and ratio > 0.0):
                raise ValueError(f"damping_ratio must be finite and > 0, got {self.damping_ratio!r}")
            set_field(self, "damping_ratio", ratio)

    def __repr__(self) -> str:
        # WHY not the nested trajectory's own repr: with its channels and limits it runs past a
        # line, and the gains are what this message adds.
        trajectory = self.trajectory
        parts = [f"trajectory=JointTrajectory(N={len(trajectory)}, joints={trajectory.joint_names})"]
        for name in (*_COLUMNS, "tool_stiffness", "tool_frame", "damping_ratio"):
            value = getattr(self, name)
            if value is not None:
                parts.append(f"{name}={short_repr(value)}")
        return f"CompliantJointTrajectory({', '.join(parts)})"

    @classmethod
    def plain(cls, trajectory: JointTrajectory) -> CompliantJointTrajectory:
        """`trajectory` with no gains: every joint runs at the board's configured values."""
        return cls(trajectory=trajectory)

    def nominal(self) -> JointTrajectory:
        """The plain path, `trajectory` itself."""
        return self.trajectory

    def gains_at(
        self, time: float, *, extrapolate: Extrapolation = "raise"
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """`(stiffness, damping, max_effort)` at `time`, each `(J,)` or None for an absent column.

        Linear between samples; a sample's own value at a sample time; NaN strictly between two
        samples when either neighbour is NaN. WHY: the type does not know a board's default, so a
        blend of "the default" with a number has no value; a waypoint that switches from default
        to explicit takes effect at that waypoint.
        """
        lower, upper, alpha = self.trajectory._bracket(np.array([float(time)]), extrapolate)
        lower, upper, weight = int(lower[0]), int(upper[0]), float(alpha[0])
        sampled = []
        for name in _COLUMNS:
            column = getattr(self, name)
            if column is None:
                sampled.append(None)
            elif weight == 0.0:
                sampled.append(column[lower].copy())
            elif weight == 1.0:
                sampled.append(column[upper].copy())
            else:
                sampled.append(column[lower] + weight * (column[upper] - column[lower]))
        return sampled[0], sampled[1], sampled[2]

    def select(self, names: Sequence[str]) -> CompliantJointTrajectory:
        """Only `names`, in that order, every column following its joint. The tool intent is per
        sample, not per joint, so it is kept whole."""
        columns = [self.trajectory.joint_index(name) for name in names]
        changes = {
            name: None if getattr(self, name) is None else getattr(self, name)[:, columns]
            for name in _COLUMNS
        }
        return self.replace(trajectory=self.trajectory.select(names), **changes)

    def time_scaled(self, factor: float) -> CompliantJointTrajectory:
        """The same plan `factor` times slower: the clock moves, every gain stays at its point."""
        return self.replace(trajectory=self.trajectory.time_scaled(factor))

    def resolve(
        self,
        jacobian: Callable[[np.ndarray], np.ndarray],
        *,
        inertia: Callable[[np.ndarray], np.ndarray] | None = None,
        overwrite: bool = False,
    ) -> CompliantJointTrajectory:
        """The per-joint columns filled from the tool intent, as a new message (this one is unchanged).

        stiffness[i, j] = sum_a tool_stiffness[i, a] * jacobian(q_i)[a, j]**2, the diagonal of
        Jᵀ K J with K diagonal; `jacobian(q) -> (3, J)` is the tool's linear Jacobian in the axes
        of `tool_frame`. With `inertia(q) -> (J,)` or `(J, J)` (its diagonal is used) damping is
        2 ζ sqrt(stiffness * inertia); without it the damping column is left as it is. Finite
        cells are kept (an explicit per-joint value beats the tool intent) unless `overwrite`.
        """
        if self.tool_stiffness is None:
            raise ValueError("nothing to resolve: this plan has no tool_stiffness")
        if inertia is not None and self.damping_ratio is None:
            raise ValueError("damping needs a damping_ratio: set it before resolving with inertia")
        positions = self.trajectory.positions
        joints = len(self.trajectory.joint_names)

        derived_stiffness = np.empty_like(positions)
        for sample, joint_positions in enumerate(positions):
            tool_jacobian = np.asarray(jacobian(joint_positions), dtype=float)
            if tool_jacobian.shape != (3, joints) or not np.isfinite(tool_jacobian).all():
                raise ValueError(
                    f"jacobian(q) must be finite and (3, {joints}), got shape {tool_jacobian.shape} "
                    f"at sample {sample}"
                )
            derived_stiffness[sample] = self.tool_stiffness[sample] @ tool_jacobian**2

        stiffness = self._filled(self.stiffness, derived_stiffness, overwrite)
        damping = self.damping
        if inertia is not None:
            derived_damping = np.empty_like(positions)
            for sample, joint_positions in enumerate(positions):
                joint_inertia = np.asarray(inertia(joint_positions), dtype=float)
                if joint_inertia.ndim == 2:
                    joint_inertia = np.diag(joint_inertia)
                if joint_inertia.shape != (joints,):
                    raise ValueError(f"inertia(q) must be ({joints},) or ({joints}, {joints})")
                derived_damping[sample] = (
                    2.0 * self.damping_ratio * np.sqrt(stiffness[sample] * joint_inertia)
                )
            damping = self._filled(self.damping, derived_damping, overwrite)
        return self.replace(stiffness=stiffness, damping=damping)

    @staticmethod
    def _filled(existing: np.ndarray | None, derived: np.ndarray, overwrite: bool) -> np.ndarray:
        if existing is None or overwrite:
            return frozen_array(derived)
        return np.where(np.isfinite(existing), existing, derived)
