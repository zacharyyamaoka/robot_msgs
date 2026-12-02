"""PlaneFit — a plane fitted to measured points, and `fit_plane`, the one function that fits it.

The method is sim2real's ``fit/belt_geometry.fit_plane``: total least squares by SVD (the normal is
the direction the centred points spread least along), then ONE re-fit on the points within
``trim_sigma`` standard deviations of the first plane. It lives here so every layer (skills,
sim2real, agents) calls the same fitter instead of an eighth copy.

Edge cases, decided once:

- ``N == 0`` or any non-finite coordinate: ``ValueError`` (a NaN point is a bug upstream, never a
  point to drop silently).
- ``rank`` counts the principal directions whose RMS spread exceeds ``collinear_tolerance``
  (metres), plus one: 3 = the points span a plane, 2 = they lie on a line (two points, or
  collinear), 1 = they coincide (one point, or all the same). ``rank < 3`` never raises; the
  plane returned is a best effort the points do not determine, and ``ok`` is False:
  rank 2 -> the plane through the line whose normal is nearest ``toward``; rank 1 -> the plane
  through the point with normal ``toward``.
- The trimmed re-fit is kept only when the first fit is rank 3, something was dropped, and the
  kept points still make a rank-3 plane of at least 3 points; otherwise every point is kept.
- ``toward=None`` means +z. The normal is flipped so ``normal · toward >= 0``; a ``toward``
  perpendicular to the normal (|dot| <= 1e-12) keeps the SVD's sign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from robot_msgs._core import Array, Msg, frozen_array, set_field
from robot_msgs.geometry import Point
from robot_msgs.shape._common import points_of, vector_of
from robot_msgs.shape.plane import Plane

_PERPENDICULAR = 1e-12


@dataclass(frozen=True, eq=False, repr=False)
class PlaneFit(Msg):
    """A plane fitted to N points. Only ``rank == 3`` with at least 3 inliers determines the plane
    (`ok`); below that, `plane` is a best effort the caller must not trust as measured."""

    plane: Plane  # unit normal
    centroid: Point  # centroid of the points the fit kept
    rms_m: float  # rms distance of the kept points to the plane
    residuals_m: Array  # (N,) signed distance of EVERY input point to the plane (dropped ones too)
    inliers: Array  # (N,) bool: points the fit kept
    rank: int  # 3 = a plane is determined; 2 = the points are collinear; 1 = coincident

    def __post_init__(self) -> None:
        if not isinstance(self.plane, Plane):
            raise ValueError(f"PlaneFit.plane must be a Plane, got {type(self.plane).__name__}")
        if not isinstance(self.centroid, Point):
            raise ValueError(
                f"PlaneFit.centroid must be a Point, got {type(self.centroid).__name__}"
            )
        set_field(self, "plane", self.plane.normalized())
        rms = float(self.rms_m)
        if not np.isfinite(rms) or rms < 0.0:
            raise ValueError(f"PlaneFit.rms_m must be finite and >= 0, got {self.rms_m}")
        set_field(self, "rms_m", rms)
        residuals = frozen_array(self.residuals_m)
        if residuals.ndim != 1 or residuals.size == 0:
            raise ValueError(
                f"PlaneFit.residuals_m needs shape (N,) with N >= 1, got {residuals.shape}"
            )
        if not np.all(np.isfinite(residuals)):
            raise ValueError("PlaneFit.residuals_m must be finite")
        set_field(self, "residuals_m", residuals)
        raw_inliers = np.asarray(self.inliers)
        if raw_inliers.dtype != np.bool_:
            raise ValueError(
                f"PlaneFit.inliers must be a bool array, got dtype {raw_inliers.dtype}"
            )
        inliers = frozen_array(raw_inliers, dtype=bool)
        if inliers.shape != residuals.shape:
            raise ValueError(
                f"PlaneFit.inliers needs the shape of residuals_m {residuals.shape}, got {inliers.shape}"
            )
        set_field(self, "inliers", inliers)
        if (
            isinstance(self.rank, bool)
            or int(self.rank) != self.rank
            or int(self.rank) not in (1, 2, 3)
        ):
            raise ValueError(f"PlaneFit.rank must be 1, 2 or 3, got {self.rank!r}")
        set_field(self, "rank", int(self.rank))

    @property
    def ok(self) -> bool:
        """The points determine the plane: rank 3 and at least 3 inliers."""
        return self.rank == 3 and self.kept >= 3

    @property
    def kept(self) -> int:
        """How many points the fit kept."""
        return int(np.count_nonzero(self.inliers))

    @property
    def normal(self) -> Array:
        """The fitted unit normal as a (3,) array."""
        return self.plane.coef[:3].copy()


def fit_plane(
    points: Any,
    *,
    toward: Any = None,
    trim_sigma: float | None = 3.0,
    collinear_tolerance: float = 1e-6,
) -> PlaneFit:
    """Total least squares (SVD) plane through (N, 3) points, one trimmed re-fit at `trim_sigma` (None: no trim).
    `toward`: a direction the normal must point along (flipped so normal · toward >= 0); default +z.
    Collinear / fewer than 3 points: returns rank < 3 with the best-effort plane, never raises for N >= 1."""
    array, _ = points_of("fit_plane(points)", points)
    if array.shape[0] == 0:
        raise ValueError("fit_plane needs at least one point, got none")
    if not np.all(np.isfinite(array)):
        raise ValueError("fit_plane needs finite points; drop NaN / inf rows before fitting")
    direction = (
        np.array([0.0, 0.0, 1.0]) if toward is None else vector_of("fit_plane(toward)", toward)
    )
    length = float(np.linalg.norm(direction))
    if not np.isfinite(length) or length == 0.0:
        raise ValueError(
            f"fit_plane(toward) needs a non-zero finite direction, got {direction.tolist()}"
        )
    direction = direction / length
    if trim_sigma is not None:
        trim_sigma = float(trim_sigma)
        if not np.isfinite(trim_sigma) or trim_sigma <= 0.0:
            raise ValueError(f"fit_plane(trim_sigma) must be positive or None, got {trim_sigma}")
    tolerance = float(collinear_tolerance)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"fit_plane(collinear_tolerance) must be finite and >= 0, got {collinear_tolerance}"
        )

    keep = np.ones(len(array), dtype=bool)
    normal, centre, rank = _svd_plane(array, direction, tolerance)
    if trim_sigma is not None and rank == 3:
        residual = (array - centre) @ normal
        trimmed = np.abs(residual) <= trim_sigma * max(float(residual.std()), 1e-12)
        if 3 <= trimmed.sum() < len(array):
            trimmed_normal, trimmed_centre, trimmed_rank = _svd_plane(
                array[trimmed], direction, tolerance
            )
            if trimmed_rank == 3:
                normal, centre, rank, keep = trimmed_normal, trimmed_centre, trimmed_rank, trimmed

    plane = Plane.from_point_normal(centre, normal)
    residuals = plane.distance(array)
    return PlaneFit(
        plane=plane,
        centroid=Point.from_array(centre),
        rms_m=float(np.sqrt(np.mean(residuals[keep] ** 2))),
        residuals_m=residuals,
        inliers=keep,
        rank=rank,
    )


def _svd_plane(
    points: np.ndarray, toward: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """(unit normal, centroid, rank) of `points`, the normal signed along `toward`."""
    centre = points.mean(axis=0)
    centred = points - centre
    _, singular, vt = np.linalg.svd(centred, full_matrices=True)
    spread = np.zeros(3)
    spread[: len(singular)] = singular / np.sqrt(
        len(points)
    )  # RMS spread (m) along each principal axis
    rank = 1 + int(np.count_nonzero(spread[:2] > tolerance))
    if rank == 3:
        normal = vt[2]
    elif rank == 2:
        # best effort: of the normals perpendicular to the line, the one nearest `toward`
        line = vt[0]
        normal = toward - (toward @ line) * line
        if np.linalg.norm(normal) <= _PERPENDICULAR:
            normal = vt[2]
    else:
        normal = toward.copy()
    normal = normal / np.linalg.norm(normal)
    if normal @ toward < -_PERPENDICULAR:
        normal = -normal
    return normal, centre, rank
