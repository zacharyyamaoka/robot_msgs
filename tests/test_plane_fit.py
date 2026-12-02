"""fit_plane / PlaneFit acceptance: every gate is against a hidden plane the test builds itself, with
thresholds set before the code ran. The oracle is closed-form maths in THIS file (a plane from a point and
normal, z = ax + by + c least squares); it never calls fit_plane's helpers. Each gate also has a test that
proves it can fail."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from robot_msgs import load
from robot_msgs.shape import Plane, PlaneFit, fit_plane

NOISE_M = 1e-4  # 0.1 mm, the probe's order of noise
MAX_TILT_DEG = 0.02  # gate: fitted normal within 0.02 deg of the truth (expected ~0.003 deg here)
MAX_OFFSET_M = (
    5e-5  # gate: the fitted plane passes within 0.05 mm of the truth at the points' centre
)
RMS_BAND = (
    0.85,
    1.15,
)  # gate: rms within 15 % of the injected noise (N = 400: sampling spread ~3.5 %)


# ---- the independent oracle -------------------------------------------------------------------------------


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / math.sqrt(float(vector @ vector))


def _in_plane_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    axis_u = _unit(np.cross(normal, helper))
    return axis_u, np.cross(normal, axis_u)


def _plane_points(point, normal, count, half_extent_m, noise_m, seed) -> np.ndarray:
    """`count` points spread over a square patch of the hidden plane, plus Gaussian noise along its normal."""
    rng = np.random.default_rng(seed)
    normal = _unit(normal)
    axis_u, axis_v = _in_plane_axes(normal)
    u, v = rng.uniform(-half_extent_m, half_extent_m, size=(2, count))
    noise = rng.normal(0.0, noise_m, size=count)
    return (
        np.asarray(point, float)
        + np.outer(u, axis_u)
        + np.outer(v, axis_v)
        + np.outer(noise, normal)
    )


def _angle_deg(a, b) -> float:
    """Unsigned angle between two lines (normals up to sign), degrees."""
    cosine = abs(float(_unit(a) @ _unit(b)))
    return math.degrees(math.acos(min(1.0, cosine)))


def _signed_distance(points, point, normal) -> np.ndarray:
    return (np.asarray(points, float) - np.asarray(point, float)) @ _unit(normal)


def _matches(fit: PlaneFit, true_point, true_normal, where) -> bool:
    """The gate: fitted normal within MAX_TILT_DEG and fitted plane within MAX_OFFSET_M of the truth at `where`."""
    fitted_normal = fit.plane.coef[:3] / np.linalg.norm(fit.plane.coef[:3])
    fitted_point = -fit.plane.coef[3] * fitted_normal
    tilt = _angle_deg(fitted_normal, true_normal)
    # distance between the planes at `where`: where projected onto the true plane, then its distance to the fit
    on_truth = np.asarray(where, float) - _signed_distance(where, true_point, true_normal) * _unit(
        true_normal
    )
    offset = abs(float((on_truth - fitted_point) @ fitted_normal))
    return tilt <= MAX_TILT_DEG and offset <= MAX_OFFSET_M


def _ols_z(points) -> tuple[float, float, float]:
    """Closed-form least squares z = a x + b y + c through the normal equations (no SVD)."""
    points = np.asarray(points, float)
    x, y, z = points.T
    count = float(len(points))
    gram = np.array(
        [
            [x @ x, x @ y, x.sum()],
            [x @ y, y @ y, y.sum()],
            [x.sum(), y.sum(), count],
        ]
    )
    rhs = np.array([x @ z, y @ z, z.sum()])
    a, b, c = np.linalg.solve(gram, rhs)
    return float(a), float(b), float(c)


TILTED_POINT = np.array([0.55, -0.10, 0.12])
TILTED_NORMAL = _unit([0.08, -0.15, 1.0])  # ~9.7 deg off vertical, the hidden truth


# ---- input validation: every input missing does not pass ---------------------------------------------------


def test_no_points_raise_instead_of_returning_a_plane():
    """With every input missing (no points) there is no plane: fit_plane raises, it never returns one."""
    with pytest.raises(ValueError):
        fit_plane(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        fit_plane([])


def test_non_finite_points_raise():
    """A NaN or inf coordinate is a bug upstream: fit_plane raises ValueError rather than dropping it."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 20, 0.1, NOISE_M, seed=1)
    for bad in (np.nan, np.inf):
        broken = points.copy()
        broken[3, 1] = bad
        with pytest.raises(ValueError):
            fit_plane(broken)


def test_bad_options_raise():
    """A zero `toward`, a non-positive trim_sigma or a wrongly shaped input is refused."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 20, 0.1, NOISE_M, seed=2)
    with pytest.raises(ValueError):
        fit_plane(points, toward=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        fit_plane(points, trim_sigma=0.0)
    with pytest.raises(ValueError):
        fit_plane(points[:, :2])


# ---- recovery of a hidden tilted plane -------------------------------------------------------------------


def test_recovers_a_hidden_tilted_plane_to_within_the_noise():
    """400 points of a hidden 9.7-deg-tilted plane with 0.1 mm noise: normal within 0.02 deg, offset within 0.05 mm, rms ~ noise."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 400, 0.2, NOISE_M, seed=7)
    fit = fit_plane(points)
    assert fit.ok and fit.rank == 3
    assert _matches(fit, TILTED_POINT, TILTED_NORMAL, where=points.mean(axis=0))
    assert RMS_BAND[0] * NOISE_M <= fit.rms_m <= RMS_BAND[1] * NOISE_M
    assert fit.residuals_m.shape == (400,) and fit.inliers.shape == (400,)
    np.testing.assert_allclose(np.linalg.norm(fit.plane.coef[:3]), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        fit.centroid.as_array(), points[fit.inliers].mean(axis=0), atol=1e-12
    )


def test_recovery_gate_rejects_a_shifted_or_tilted_truth():
    """Mutation: the same fit checked against a truth shifted 0.2 mm, or tilted 0.1 deg, must NOT pass the gate."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 400, 0.2, NOISE_M, seed=7)
    fit = fit_plane(points)
    centre = points.mean(axis=0)
    assert not _matches(fit, TILTED_POINT + 2e-4 * TILTED_NORMAL, TILTED_NORMAL, where=centre)
    axis_u, _ = _in_plane_axes(TILTED_NORMAL)
    tilted = _unit(TILTED_NORMAL + math.tan(math.radians(0.1)) * axis_u)
    assert not _matches(fit, TILTED_POINT, tilted, where=centre)


def test_recovery_gate_rejects_points_from_another_plane():
    """Mutation: points swapped for those of a neighbouring plane (1 mm away) fit a plane the gate rejects."""
    other = _plane_points(
        TILTED_POINT + 1e-3 * TILTED_NORMAL, TILTED_NORMAL, 400, 0.2, NOISE_M, seed=7
    )
    fit = fit_plane(other)
    assert not _matches(fit, TILTED_POINT, TILTED_NORMAL, where=other.mean(axis=0))


# ---- the trimmed re-fit ---------------------------------------------------------------------------------


def _with_outlier(seed=11):
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 60, 0.15, NOISE_M, seed=seed)
    outlier_index = 17
    points[outlier_index] = (
        points[outlier_index] + 0.020 * TILTED_NORMAL
    )  # 20 mm off the hidden plane
    return points, outlier_index


def test_an_outlier_is_trimmed_but_its_residual_is_still_reported():
    """A point 20 mm off the plane: inliers is False for it only, residuals_m still reports ~+20 mm, the plane is unharmed."""
    points, outlier_index = _with_outlier()
    fit = fit_plane(points)
    expected_inliers = np.ones(len(points), dtype=bool)
    expected_inliers[outlier_index] = False
    np.testing.assert_array_equal(fit.inliers, expected_inliers)
    assert fit.kept == len(points) - 1
    oracle = _signed_distance(points[outlier_index], TILTED_POINT, TILTED_NORMAL)
    assert abs(fit.residuals_m[outlier_index] - oracle) <= 1e-4
    assert _matches(fit, TILTED_POINT, TILTED_NORMAL, where=points[expected_inliers].mean(axis=0))
    assert (
        fit.rms_m <= RMS_BAND[1] * NOISE_M * 1.2
    )  # the kept points only; small N, so a looser band


def test_without_trimming_the_outlier_is_kept_and_pulls_the_plane():
    """Mutation: trim_sigma=None keeps the outlier (all inliers True) and the fit then fails the recovery gate."""
    points, _ = _with_outlier()
    fit = fit_plane(points, trim_sigma=None)
    assert fit.inliers.all()
    assert not _matches(fit, TILTED_POINT, TILTED_NORMAL, where=points.mean(axis=0))


# ---- rank: collinear and coincident points ------------------------------------------------------------------


def test_collinear_points_are_rank_two_and_not_ok():
    """Points on a line (exact, and with 1e-9 m jitter) give rank 2 and ok False, without raising."""
    rng = np.random.default_rng(3)
    along = np.linspace(-0.2, 0.2, 25)
    line = np.array([0.3, 0.1, 0.05]) + np.outer(along, _unit([1.0, 2.0, 0.5]))
    for points in (line, line + rng.normal(0.0, 1e-9, size=line.shape)):
        fit = fit_plane(points)
        assert fit.rank == 2 and not fit.ok
        assert np.all(np.isfinite(fit.plane.coef))
        np.testing.assert_allclose(
            fit.residuals_m, 0.0, atol=1e-8
        )  # the best-effort plane holds the line


def test_two_points_are_rank_two():
    """Two distinct points determine a line, not a plane: rank 2, ok False."""
    fit = fit_plane([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0)])
    assert fit.rank == 2 and not fit.ok
    assert fit.normal @ np.array([0.0, 0.0, 1.0]) > 0.999  # best effort: the normal nearest +z


def test_a_single_point_is_rank_one():
    """One point (or many coincident ones) gives rank 1, ok False, a plane through it with normal +z."""
    for points in ([(0.2, -0.1, 0.3)], np.tile([0.2, -0.1, 0.3], (8, 1))):
        fit = fit_plane(points)
        assert fit.rank == 1 and not fit.ok
        np.testing.assert_allclose(fit.normal, [0.0, 0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(fit.residuals_m, 0.0, atol=1e-12)
        np.testing.assert_allclose(fit.centroid.as_array(), [0.2, -0.1, 0.3], atol=1e-12)
    flipped = fit_plane([(0.2, -0.1, 0.3)], toward=(0.0, 1.0, 0.0))
    np.testing.assert_allclose(flipped.normal, [0.0, 1.0, 0.0], atol=1e-12)


def test_three_points_in_a_triangle_are_a_plane():
    """Mutation of the collinear case: three points NOT in a line are rank 3 and ok."""
    fit = fit_plane([(0.0, 0.0, 0.1), (0.1, 0.0, 0.1), (0.0, 0.1, 0.1)])
    assert fit.rank == 3 and fit.ok
    np.testing.assert_allclose(fit.normal, [0.0, 0.0, 1.0], atol=1e-12)


# ---- the normal's sign -------------------------------------------------------------------------------------


def test_toward_flips_the_normal():
    """Default normal points along +z; toward=-z flips it; residual signs flip with it."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 50, 0.1, NOISE_M, seed=5)
    up = fit_plane(points)
    down = fit_plane(points, toward=(0.0, 0.0, -1.0))
    assert up.normal[2] > 0.0 and down.normal[2] < 0.0
    np.testing.assert_allclose(up.normal, -down.normal, atol=1e-12)
    np.testing.assert_allclose(up.residuals_m, -down.residuals_m, atol=1e-12)


def test_a_wall_takes_its_sign_from_toward_and_a_perpendicular_toward_keeps_the_svd_sign():
    """A vertical wall: toward=+x / -x orient it; the default +z is perpendicular, keeps a valid ±x normal."""
    wall = _plane_points([1.0, 0.0, 0.3], [1.0, 0.0, 0.0], 50, 0.2, NOISE_M, seed=9)
    plus = fit_plane(wall, toward=(1.0, 0.0, 0.0))
    minus = fit_plane(wall, toward=(-1.0, 0.0, 0.0))
    default = fit_plane(wall)
    assert plus.normal[0] > 0.999 and minus.normal[0] < -0.999
    assert abs(default.normal[0]) > 0.999  # sign is the SVD's: either, but a valid wall normal
    np.testing.assert_allclose(fit_plane(wall).normal, default.normal)  # deterministic


# ---- residuals ---------------------------------------------------------------------------------------------


def test_residual_signs_agree_with_plane_distance_and_the_truth():
    """residuals_m equals fit.plane.distance(points), and its sign matches each point's side of the hidden plane."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 80, 0.1, 2e-3, seed=13)
    fit = fit_plane(points, trim_sigma=None)
    np.testing.assert_allclose(fit.residuals_m, fit.plane.distance(points), atol=1e-15)
    truth = _signed_distance(points, TILTED_POINT, TILTED_NORMAL)
    clear = (
        np.abs(truth) > 2e-4
    )  # away from the plane, where a 0.0x mm fit error cannot flip the side
    assert clear.sum() > 40
    assert np.all(np.sign(fit.residuals_m[clear]) == np.sign(truth[clear]))
    assert not np.all(
        np.sign(fit.residuals_m[clear]) == -np.sign(truth[clear])
    )  # the check can fail


# ---- the record ------------------------------------------------------------------------------------------


def test_round_trips_through_json_and_files(tmp_path):
    """to_dict -> json -> from_dict, and save/load, give back an equal PlaneFit (inliers stay bool)."""
    points, _ = _with_outlier()
    fit = fit_plane(points)
    back = PlaneFit.from_dict(json.loads(json.dumps(fit.to_dict())))
    assert back == fit
    assert back.inliers.dtype == np.bool_ and back.rank == fit.rank and back.ok == fit.ok
    fit.save(tmp_path / "fit.json")
    assert load(tmp_path / "fit.json") == fit
    assert fit_plane(points[:2]) != fit  # equality can fail


def test_planefit_validates_its_fields():
    """A PlaneFit with mismatched lengths, a non-bool mask, rank 4 or a negative rms is refused."""
    fit = fit_plane(_plane_points(TILTED_POINT, TILTED_NORMAL, 10, 0.1, NOISE_M, seed=4))
    with pytest.raises(ValueError):
        fit.replace(inliers=fit.inliers[:5])
    with pytest.raises(ValueError):
        fit.replace(inliers=fit.inliers.astype(float))
    with pytest.raises(ValueError):
        fit.replace(rank=4)
    with pytest.raises(ValueError):
        fit.replace(rms_m=-1.0)
    with pytest.raises(ValueError):
        fit.replace(residuals_m=np.full(10, np.nan))
    assert isinstance(fit.plane, Plane)


def test_inputs_are_not_mutated():
    """fit_plane returns a new value and leaves the caller's array untouched."""
    points = _plane_points(TILTED_POINT, TILTED_NORMAL, 30, 0.1, NOISE_M, seed=6)
    before = points.copy()
    fit_plane(points, toward=np.array([0.0, 0.0, 1.0]))
    np.testing.assert_array_equal(points, before)


# ---- cross-check against an independent closed-form fit ---------------------------------------------------


NEAR_FLAT = (0.012, -0.020, 0.300)  # hidden z = a x + b y + c: about 1.3 deg off horizontal


def _near_flat_points(c_offset_m=0.0, seed=21) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b, c = NEAR_FLAT
    x, y = rng.uniform(-0.2, 0.2, size=(2, 300))
    z = a * x + b * y + c + c_offset_m + rng.normal(0.0, NOISE_M, size=300)
    return np.column_stack([x, y, z])


def _agrees_with_ols(fit: PlaneFit, points) -> bool:
    a, b, c = _ols_z(points)
    ols_normal = _unit([-a, -b, 1.0])
    centre = points.mean(axis=0)
    fitted_z = (
        centre[2] - fit.plane.distance(centre) / fit.normal[2]
    )  # the fitted plane's height above the centre
    ols_z = a * centre[0] + b * centre[1] + c
    return _angle_deg(fit.normal, ols_normal) <= 0.01 and abs(fitted_z - ols_z) <= 1e-5


def test_agrees_with_a_closed_form_least_squares_fit_on_a_near_horizontal_plane():
    """On a near-horizontal plane, TLS and the normal-equation fit z = ax + by + c agree within 0.01 deg and 0.01 mm."""
    points = _near_flat_points()
    fit = fit_plane(points)
    assert fit.ok and fit.normal[2] > 0.0
    assert _agrees_with_ols(fit, points)
    a, b, _ = NEAR_FLAT
    assert _angle_deg(fit.normal, _unit([-a, -b, 1.0])) <= MAX_TILT_DEG


def test_closed_form_cross_check_can_fail():
    """Mutation: the TLS fit of these points checked against the OLS fit of points 0.1 mm higher must disagree."""
    fit = fit_plane(_near_flat_points())
    assert not _agrees_with_ols(fit, _near_flat_points(c_offset_m=1e-4))
