"""CompliantJointTrajectory — the ruler, written 2026-12-02 BEFORE the type exists (read-only to its builder).

Zach, 2026-12-02 (Daily Note, "Turning off the descent guard"): *"another controller we can use beside the JTC.
And then we can have JointTrajectory Type that aloows for these stiffness information to be added. That bigger
type of message we can always reduce to the normal joint trajectory one."* Plan note: vault `Projects/BAM
Robotics/Notes/Turning Off the Descent Guard — Sharpened Thinking and Plan (2026-12-02).md`, "The type and the
controller". Spec: docs/DESIGN.md "Compliant joint trajectory".

The contract these tests pin (a builder that cannot pass one reports FAIL; it never edits this file):

- `robot_msgs.trajectory.CompliantJointTrajectory`, one file `trajectory/compliant_joint_trajectory.py`, a
  `Msg` (frozen, eq=False, repr=False, kw_only) that WRAPS a `JointTrajectory` (field `trajectory`), as
  `ConditionalJointTrajectory` does. WHY wrap, not subclass (plan note, "Decided"): a subclass would pass every
  `isinstance(x, JointTrajectory)` check in every controller, so a JTC handed the richer type would silently
  drop its gains; WHY not `channels`: the controllers' sampler ignores channels today, the same silent drop.
- Per point, per joint, each optional, shape (N, J) in the trajectory's sample and joint order:
  `stiffness` (N·m/rad), `damping` (N·m·s/rad), `max_effort` (N·m).
  - a column that is `None` = the board's configured value for every joint at every sample (a controller sends
    `None` in that `ServoCommand` field);
  - a NaN cell = that joint's board default at that sample (the controller sends NaN for that servo), exactly
    `ServoCommand`'s per-servo NaN rule (robot_msgs 0.8);
  - every other cell is finite and >= 0; +inf is refused (an uncapped joint is NaN, not inf: ServoCommand's
    0.8 WHY).
- Sampling (`gains_at`) is linear between samples for all three columns, on the trajectory's own `t` axis, with
  `extrapolate="raise" | "clamp"` as `Trajectory.at`. At a sample time a cell is that sample's value. Strictly
  between two samples a cell is NaN if either neighbour is NaN. WHY: the type does not know a board's default,
  so a blend of "the default" with a number has no value; a waypoint that switches from default to explicit
  takes effect at that waypoint.
- Optional planner intent: `tool_stiffness` (N/m, shape (N, 3)) along the axes x, y, z of the frame named
  `tool_frame`, and `damping_ratio` (dimensionless, > 0). `resolve(jacobian, *, inertia=None, overwrite=False)`
  is pure and fills the per-joint columns at plan time:
  - `jacobian(q) -> (3, J)`: the tool's linear Jacobian at joint positions q, its rows the axes of `tool_frame`
    (the caller's model; the type imports none);
  - stiffness[i, j] = sum_a tool_stiffness[i, a] * jacobian(q_i)[a, j]**2  (= diag(J^T K J), K diagonal);
  - with `inertia(q) -> (J,)` or `(J, J)` (its diagonal is used): damping[i, j] = 2 * damping_ratio *
    sqrt(stiffness[i, j] * inertia(q_i)[j]); without `inertia` the damping column is left as it is;
  - cells that are already finite are kept (an explicit per-joint value beats the tool intent) unless
    `overwrite=True`; NaN cells and absent columns are filled; the tool intent stays on the result.
- `nominal()` returns `trajectory` itself, untouched. `plain(trajectory)` wraps one with no columns.
- `select(names)` and `time_scaled(factor)` keep the columns consistent with the trajectory; `to_dict` /
  `from_dict` and `save` / `load` are lossless (NaN cells, None columns).
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import robot_msgs
from robot_msgs._core import Msg
from robot_msgs.control import ServoCommand
from robot_msgs.std import Header
from robot_msgs.trajectory import JointTrajectory

NAMES = ("j1", "j2", "c1")
T = np.array([0.0, 0.1, 0.3, 0.6])
POSITIONS = np.array([[0.0, 1.0, -1.0], [0.1, 0.9, -0.9], [0.3, 0.7, -0.7], [0.6, 0.4, -0.4]])
# Every column differs per joint AND per sample, so a dropped column, a mis-ordered joint or a held (not
# interpolated) value all change a number the tests read.
STIFFNESS = np.array([[10.0, 20.0, 30.0], [11.0, 22.0, 33.0], [13.0, 26.0, 39.0], [16.0, 32.0, 48.0]])
DAMPING = np.array([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5], [2.0, 3.0, 4.0], [2.5, 3.5, 4.5]])
MAX_EFFORT = np.array([[5.0, 6.0, 7.0], [5.5, 6.5, 7.5], [4.0, 3.0, 2.0], [1.0, 1.5, 0.5]])


def CompliantJointTrajectory():  # noqa: N802 - the type, imported late so collection works before the build
    from robot_msgs.trajectory import CompliantJointTrajectory as cls

    return cls


def base(**changes) -> JointTrajectory:
    fields = dict(
        t=T,
        joint_names=NAMES,
        positions=POSITIONS,
        velocities=np.gradient(POSITIONS, T, axis=0),
        effort=np.full((4, 3), 0.25),
        header=Header(stamp=100.0, frame_id="base_link"),
    )
    fields.update(changes)
    return JointTrajectory(**fields)


def compliant(**changes):
    fields = dict(trajectory=base(), stiffness=STIFFNESS, damping=DAMPING, max_effort=MAX_EFFORT)
    fields.update(changes)
    return CompliantJointTrajectory()(**fields)


# ── the type: where it lives and what it is ──────────────────────────────────────────────────────────────────


def test_it_is_a_frozen_keyword_only_message_exported_from_trajectory():
    cls = CompliantJointTrajectory()
    assert issubclass(cls, Msg)
    assert not issubclass(cls, JointTrajectory), "it wraps a JointTrajectory, it is not one (see the module doc)"
    params = cls.__dataclass_params__
    # ruler fix (2026-12-02, not the builder): `_DataclassParams.kw_only` exists only on Python 3.12+, and robot_msgs supports 3.11
    # (CI red on 3.11 only). Keyword-only is the same property read from each field where the params lack it.
    kw_only = getattr(params, "kw_only", None)
    if kw_only is None:
        kw_only = all(f.kw_only for f in dataclasses.fields(cls))
    assert params.frozen and not params.eq and not params.repr and kw_only
    assert cls.__module__ == "robot_msgs.trajectory.compliant_joint_trajectory"
    # dispatcher ruler fix (2026-12-02): message_types() is keyed by type_name ("trajectory/..."), as
    # test_conditional_joint_trajectory.py checks it; the bare class name can never be a key
    assert robot_msgs.message_types()[cls.type_name] is cls
    fields = {f.name for f in dataclasses.fields(cls)}
    assert {"trajectory", "stiffness", "damping", "max_effort", "tool_stiffness", "tool_frame",
            "damping_ratio", "header"} <= fields


def test_the_catalog_carries_an_example_with_columns_nan_cells_and_tool_intent():
    from catalog import EXAMPLES

    examples = [e for e in EXAMPLES if type(e).__name__ == "CompliantJointTrajectory"]
    assert examples, "tests/catalog.py must exemplify CompliantJointTrajectory (the contract tests cover it)"
    example = examples[0]
    assert example.stiffness is not None and np.isnan(example.stiffness).any()
    assert example.damping is not None and example.max_effort is not None
    assert example.tool_stiffness is not None and example.tool_frame


def test_it_refuses_anything_but_a_joint_trajectory():
    cls = CompliantJointTrajectory()
    with pytest.raises(TypeError):
        cls(trajectory=POSITIONS)
    with pytest.raises(TypeError):
        cls(trajectory=None)


def test_the_type_imports_no_robot_model():
    probe = (
        "import sys; from robot_msgs.trajectory import CompliantJointTrajectory; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'mujoco', 'robot_models', 'pinocchio', 'scipy', 'robot_controllers', 'robot_reach'}))"
    )
    # WHY no -I: -I ignores PYTHONPATH, so the probe would import whatever robot_msgs is installed, not this one
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(Path(robot_msgs.__file__).parents[1])},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


# ── reduction to the plain trajectory ────────────────────────────────────────────────────────────────────────


def test_nominal_is_the_wrapped_trajectory_itself_and_plain_has_no_columns():
    trajectory = base()
    message = compliant(trajectory=trajectory)
    assert message.nominal() is trajectory
    assert type(message.nominal()) is JointTrajectory
    plain = CompliantJointTrajectory().plain(trajectory)
    assert plain.nominal() is trajectory
    assert plain.stiffness is None and plain.damping is None and plain.max_effort is None
    assert plain.tool_stiffness is None and plain.tool_frame is None and plain.damping_ratio is None


def test_nominal_never_mutates_and_the_columns_are_frozen_copies():
    stiffness = STIFFNESS.copy()
    trajectory = base()
    before = trajectory.positions.copy()
    message = compliant(trajectory=trajectory, stiffness=stiffness)
    stiffness[0, 0] = 999.0  # the caller's array changes after construction: the message must not
    assert message.stiffness[0, 0] == 10.0
    for column in (message.stiffness, message.damping, message.max_effort):
        assert not column.flags.writeable
    nominal = message.nominal()
    np.testing.assert_array_equal(nominal.positions, before)
    assert nominal == base()
    assert message == compliant(trajectory=base())  # calling nominal() changed nothing on the message


# ── validation ───────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("column", ["stiffness", "damping", "max_effort"])
@pytest.mark.parametrize(
    "shape", [(4, 2), (4, 4), (3, 3), (5, 3), (4,), (4, 3, 1)], ids=lambda s: "x".join(map(str, s))
)
def test_a_column_must_be_samples_by_joints(column, shape):
    with pytest.raises(ValueError, match=column):
        compliant(**{column: np.ones(shape)})


@pytest.mark.parametrize("column", ["stiffness", "damping", "max_effort"])
@pytest.mark.parametrize("bad", [-1.0, np.inf, -np.inf])
def test_a_cell_is_finite_and_non_negative_or_nan(column, bad):
    values = {"stiffness": STIFFNESS, "damping": DAMPING, "max_effort": MAX_EFFORT}[column].copy()
    values[2, 1] = bad
    with pytest.raises(ValueError, match=column):
        compliant(**{column: values})
    values[2, 1] = np.nan
    assert np.isnan(getattr(compliant(**{column: values}), column)[2, 1])


def test_tool_intent_is_validated():
    with pytest.raises(ValueError, match="tool_stiffness"):
        compliant(tool_stiffness=np.ones((4, 2)), tool_frame="tool")
    with pytest.raises(ValueError, match="tool_stiffness"):
        compliant(tool_stiffness=np.ones((3, 3)), tool_frame="tool")
    with pytest.raises(ValueError, match="tool_stiffness"):
        compliant(tool_stiffness=np.full((4, 3), -1.0), tool_frame="tool")
    with pytest.raises(ValueError, match="tool_stiffness"):
        compliant(tool_stiffness=np.full((4, 3), np.nan), tool_frame="tool")
    with pytest.raises(ValueError, match="tool_frame"):
        compliant(tool_stiffness=np.ones((4, 3)))  # stiffness along the axes of which frame?
    with pytest.raises(ValueError, match="tool_frame"):
        compliant(tool_frame="tool")  # a frame with no stiffness in it
    for ratio in (0.0, -0.5, np.nan, np.inf):
        with pytest.raises(ValueError, match="damping_ratio"):
            compliant(damping_ratio=ratio)
    ok = compliant(tool_stiffness=np.full((4, 3), 500.0), tool_frame="tool", damping_ratio=0.7)
    assert ok.tool_stiffness.shape == (4, 3) and ok.tool_frame == "tool" and ok.damping_ratio == 0.7


# ── sampling: per joint, linear, NaN-aware ───────────────────────────────────────────────────────────────────


def test_gains_at_a_sample_time_is_that_row_in_joint_order():
    message = compliant()
    for index, time in enumerate(T):
        stiffness, damping, max_effort = message.gains_at(float(time))
        np.testing.assert_array_equal(stiffness, STIFFNESS[index])
        np.testing.assert_array_equal(damping, DAMPING[index])
        np.testing.assert_array_equal(max_effort, MAX_EFFORT[index])


def test_gains_at_is_linear_between_samples_for_all_three_columns():
    message = compliant()
    time = 0.1 + 0.25 * (0.3 - 0.1)  # a quarter of the way from sample 1 to sample 2
    stiffness, damping, max_effort = message.gains_at(time)
    np.testing.assert_allclose(stiffness, 0.75 * STIFFNESS[1] + 0.25 * STIFFNESS[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(damping, 0.75 * DAMPING[1] + 0.25 * DAMPING[2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(max_effort, 0.75 * MAX_EFFORT[1] + 0.25 * MAX_EFFORT[2], rtol=0, atol=1e-12)


def test_an_absent_column_samples_as_none():
    message = compliant(damping=None, max_effort=None)
    stiffness, damping, max_effort = message.gains_at(0.2)
    assert stiffness is not None and damping is None and max_effort is None


def test_a_nan_neighbour_makes_the_cell_nan_only_strictly_between_and_only_for_that_joint():
    stiffness = STIFFNESS.copy()
    stiffness[2, 1] = np.nan  # j2 at t = 0.3 s: the board's default
    message = compliant(stiffness=stiffness)
    between, _, _ = message.gains_at(0.2)  # between samples 1 and 2
    assert np.isnan(between[1])
    assert between[0] == pytest.approx(0.5 * (11.0 + 13.0)) and between[2] == pytest.approx(0.5 * (33.0 + 39.0))
    at_sample_1, _, _ = message.gains_at(0.1)  # its next neighbour is NaN, but at the sample it is the sample's
    assert at_sample_1[1] == 22.0
    at_sample_2, _, _ = message.gains_at(0.3)
    assert np.isnan(at_sample_2[1])
    after, _, _ = message.gains_at(0.45)  # between sample 2 (NaN) and 3
    assert np.isnan(after[1]) and after[0] == pytest.approx(14.5)


def test_gains_at_extrapolation_follows_trajectory_at():
    message = compliant()
    with pytest.raises(ValueError):
        message.gains_at(0.7)
    with pytest.raises(ValueError):
        message.gains_at(-0.1)
    late, _, _ = message.gains_at(5.0, extrapolate="clamp")
    early, _, _ = message.gains_at(-1.0, extrapolate="clamp")
    np.testing.assert_array_equal(late, STIFFNESS[-1])
    np.testing.assert_array_equal(early, STIFFNESS[0])


def test_the_sampled_gains_make_a_valid_servo_command():
    stiffness = STIFFNESS.copy()
    stiffness[:, 2] = np.nan
    message = compliant(stiffness=stiffness)
    k, d, m = message.gains_at(0.2)
    state = message.nominal().joint_state_at(0.2)
    command = ServoCommand(name=message.nominal().joint_names, position=state.position, stiffness=k, damping=d,
                           max_effort=m)
    assert np.isnan(command.stiffness[2]) and command.damping[0] == pytest.approx(1.75)


# ── views that keep columns consistent ───────────────────────────────────────────────────────────────────────


def test_select_reorders_every_column_with_its_joint():
    message = compliant(tool_stiffness=np.full((4, 3), 800.0), tool_frame="tool", damping_ratio=0.5)
    picked = message.select(["c1", "j1"])
    assert picked.nominal() == base().select(["c1", "j1"])
    assert picked.nominal().joint_names == ("c1", "j1")
    np.testing.assert_array_equal(picked.stiffness, STIFFNESS[:, [2, 0]])
    np.testing.assert_array_equal(picked.damping, DAMPING[:, [2, 0]])
    np.testing.assert_array_equal(picked.max_effort, MAX_EFFORT[:, [2, 0]])
    np.testing.assert_array_equal(picked.tool_stiffness, message.tool_stiffness)  # per sample, not per joint
    assert picked.tool_frame == "tool" and picked.damping_ratio == 0.5
    with pytest.raises(KeyError):
        message.select(["nope"])


def test_select_keeps_absent_columns_absent():
    picked = compliant(damping=None).select(["j2"])
    assert picked.damping is None
    np.testing.assert_array_equal(picked.stiffness, STIFFNESS[:, [1]])


def test_time_scaled_moves_the_clock_and_keeps_every_gain_at_its_point():
    message = compliant(tool_stiffness=np.full((4, 3), 800.0), tool_frame="tool")
    slower = message.time_scaled(2.0)
    assert slower.nominal() == base().time_scaled(2.0)
    np.testing.assert_array_equal(slower.stiffness, STIFFNESS)
    np.testing.assert_array_equal(slower.damping, DAMPING)
    np.testing.assert_array_equal(slower.max_effort, MAX_EFFORT)
    np.testing.assert_array_equal(slower.tool_stiffness, message.tool_stiffness)
    for time in (0.05, 0.2, 0.45):
        for original, scaled in zip(message.gains_at(time), slower.gains_at(2.0 * time), strict=True):
            np.testing.assert_allclose(scaled, original, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        message.time_scaled(0.0)


# ── storage ──────────────────────────────────────────────────────────────────────────────────────────────────


def nan_rich():
    stiffness = STIFFNESS.copy()
    stiffness[1, 0] = np.nan
    return compliant(stiffness=stiffness, damping=None, tool_stiffness=np.array([[0.0, 0.0, 500.0]] * 4),
                     tool_frame="tool", damping_ratio=0.8, header=Header(stamp=3.5, frame_id="base_link"))


def test_dict_round_trip_is_lossless():
    message = nan_rich()
    cls = CompliantJointTrajectory()
    back = cls.from_dict(json.loads(json.dumps(message.to_dict())))
    assert back == message
    assert back.damping is None and np.isnan(back.stiffness[1, 0])
    assert back.nominal() == message.nominal()


@pytest.mark.parametrize("suffix", [".json", ".npz"])
def test_save_and_load_are_lossless(tmp_path, suffix):
    message = nan_rich()
    path = tmp_path / f"plan{suffix}"
    message.save(path)
    back = CompliantJointTrajectory().load(path)
    assert back == message
    np.testing.assert_array_equal(back.max_effort, MAX_EFFORT)


def test_equality_sees_every_column():
    assert compliant() == compliant()
    assert compliant() != compliant(stiffness=STIFFNESS * 2.0)
    assert compliant() != compliant(damping=None)
    assert compliant() != compliant(max_effort=MAX_EFFORT + 0.5)


# ── resolve: the planner's tool stiffness → per-joint columns, at plan time ──────────────────────────────────


def jacobian(q):
    """A made-up (3, J) tool Jacobian that changes with q, so a resolve that evaluates it at one sample only (or
    at the wrong sample) gives other numbers."""
    q = np.asarray(q, dtype=float)
    return np.array(
        [
            [1.0 + q[0], 0.5, 0.0],
            [0.0, 2.0 * np.cos(q[1]), 0.3],
            [0.2, 0.1 + q[2], 1.0 + q[1] ** 2],
        ]
    )


TOOL_K = np.array([[100.0, 200.0, 300.0], [100.0, 200.0, 250.0], [100.0, 200.0, 100.0], [50.0, 50.0, 50.0]])


def expected_joint_stiffness():
    return np.array(
        [np.einsum("a,aj->j", TOOL_K[i], jacobian(POSITIONS[i]) ** 2) for i in range(len(T))]
    )


def test_resolve_fills_stiffness_with_the_diagonal_of_jt_k_j_at_each_sample():
    message = CompliantJointTrajectory()(trajectory=base(), tool_stiffness=TOOL_K, tool_frame="tool")
    resolved = message.resolve(jacobian)
    np.testing.assert_allclose(resolved.stiffness, expected_joint_stiffness(), rtol=1e-12, atol=0)
    # the oracle: the full matrix's diagonal, per sample
    for i in range(len(T)):
        j_matrix = jacobian(POSITIONS[i])
        full = j_matrix.T @ np.diag(TOOL_K[i]) @ j_matrix
        np.testing.assert_allclose(resolved.stiffness[i], np.diag(full), rtol=1e-12)
    assert resolved.damping is None  # no inertia given: damping untouched
    np.testing.assert_array_equal(resolved.tool_stiffness, TOOL_K)  # the intent stays visible
    assert resolved.tool_frame == "tool"
    assert resolved.nominal() is message.nominal()
    assert message.stiffness is None  # pure: the original is unchanged


@pytest.mark.parametrize("matrix", [False, True], ids=["inertia_vector", "mass_matrix_diagonal"])
def test_resolve_sets_damping_from_the_ratio_and_the_supplied_inertia(matrix):
    inertia_vector = lambda q: np.array([0.10, 0.03 + 0.01 * q[1] ** 2, 0.002])  # noqa: E731

    def inertia(q):
        vector = inertia_vector(q)
        if not matrix:
            return vector
        full = np.full((3, 3), 0.001)
        np.fill_diagonal(full, vector)
        return full

    message = CompliantJointTrajectory()(
        trajectory=base(), tool_stiffness=TOOL_K, tool_frame="tool", damping_ratio=0.7
    )
    resolved = message.resolve(jacobian, inertia=inertia)
    stiffness = expected_joint_stiffness()
    expected = np.array([2.0 * 0.7 * np.sqrt(stiffness[i] * inertia_vector(POSITIONS[i])) for i in range(len(T))])
    np.testing.assert_allclose(resolved.damping, expected, rtol=1e-12)


def test_resolve_keeps_explicit_cells_fills_nan_cells_and_overwrite_replaces_all():
    explicit = np.full((4, 3), np.nan)
    explicit[:, 0] = 7.0  # the planner pinned j1
    message = CompliantJointTrajectory()(
        trajectory=base(), stiffness=explicit, tool_stiffness=TOOL_K, tool_frame="tool"
    )
    resolved = message.resolve(jacobian)
    expected = expected_joint_stiffness()
    np.testing.assert_array_equal(resolved.stiffness[:, 0], 7.0)
    np.testing.assert_allclose(resolved.stiffness[:, 1:], expected[:, 1:], rtol=1e-12)
    overwritten = message.resolve(jacobian, overwrite=True)
    np.testing.assert_allclose(overwritten.stiffness, expected, rtol=1e-12)
    np.testing.assert_array_equal(message.stiffness[:, 0], 7.0)  # pure
    assert np.isnan(message.stiffness[:, 1:]).all()


def test_resolve_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="tool_stiffness"):
        compliant().resolve(jacobian)  # nothing to resolve from
    intent = CompliantJointTrajectory()(trajectory=base(), tool_stiffness=TOOL_K, tool_frame="tool")
    with pytest.raises(ValueError, match="damping_ratio"):
        intent.resolve(jacobian, inertia=lambda q: np.ones(3))
    with pytest.raises(ValueError, match="jacobian"):
        intent.resolve(lambda q: np.ones((3, 2)))  # not (3, J)
    with pytest.raises(ValueError, match="jacobian"):
        intent.resolve(lambda q: np.full((3, 3), np.nan))


def test_a_resolved_message_still_round_trips_and_reduces():
    resolved = CompliantJointTrajectory()(
        trajectory=base(), tool_stiffness=TOOL_K, tool_frame="tool", damping_ratio=0.7
    ).resolve(jacobian, inertia=lambda q: np.array([0.1, 0.03, 0.002]))
    back = type(resolved).from_dict(json.loads(json.dumps(resolved.to_dict())))
    assert back == resolved
    assert back.nominal() == base()
