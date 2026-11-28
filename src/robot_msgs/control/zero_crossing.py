"""The zero of a joint hanging under gravity, from recorded curves: the math behind the `ZeroCrossing` primitive. Pure functions.

    sweep = sweep_zero(up, down, trim_rad=..., bin_rad=..., saturated_nm=..., window_rad=...)   # [(position, effort)] up and down
    check = release_zero([(side, released_at, rest), ...], min_swing_rad=...)                    # the cross-check

The sweep is the zero (robot_sdk reports/skill-types-and-pendulum-homing-2026-11-28.html, section 3): holding position through a
slow sweep, the drive's torque is gravity + friction going up and gravity - friction coming down, so their MEAN is gravity alone and
crosses zero at the bottom; friction (Coulomb and viscous, both odd in velocity) cancels. A limp drop instead stops anywhere in the
friction band, |q - bottom| <= asin(friction / gravity) (9.3 deg on CAN 11: 0.75 of 4.66 N.m).

WHY the releases are read through a swing model, not plainly averaged (measured 2026-11-28 on CAN 11's twin of record, release angle
against rest every 2 deg from -30 to +30 deg of the bottom): a released pendulum swings through the bottom once and loses ~32 % of its
swing on the way, so a rest is r = c - k a above and -c - k a below the bottom (k ~0.68 there), NOT a mirror of its release unless
the two releases straddle the unknown bottom symmetrically. A static sequence cannot place them so, and the plain mean of four rests
was off by up to 0.70 deg over starts across the band. r = (1 + k) b + side c - k a is linear in ((1 + k) b, c, k): four releases at
two lifts give the bottom by least squares (0.07 deg worst over the same starts) with one spare equation (the residual).

Angles are rad and torques N.m; degrees only in text a person reads.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ZeroReport:
    """One `ZeroCrossing`: `zero` the measured zero (rad, the frame BEFORE any define it made; nan when it refused), `defined` the
    value it defined there (None if none), `sweep` / `releases` what each measurement found, `disagreement` releases - sweep (rad,
    nan without a cross-check), `refused` why it refused ('' if it did not)."""

    joint: str
    zero: float
    defined: float | None = None
    sweep: dict[str, Any] = field(default_factory=dict)
    releases: dict[str, Any] = field(default_factory=dict)
    disagreement: float = math.nan
    refused: str = ""


def binned(rows: Sequence[tuple[float, float]], bin_rad: float, lo: float, hi: float) -> dict[int, tuple[float, float]]:
    """{bin: (mean position, mean effort)} of the rows with position in [lo, hi]."""
    sums: dict[int, list[float]] = {}
    for q, e in rows:
        if lo <= q <= hi:
            acc = sums.setdefault(math.floor(q / bin_rad), [0.0, 0.0, 0.0])
            acc[0] += q
            acc[1] += e
            acc[2] += 1.0
    return {b: (s[0] / s[2], s[1] / s[2]) for b, s in sums.items()}


def sweep_zero(up: Sequence[tuple[float, float]], down: Sequence[tuple[float, float]], *, trim_rad: float, bin_rad: float,
                 saturated_nm: float, window_rad: float, min_bins: int = 10, min_samples: int = 20) -> dict[str, object]:
    """The bottom from the two sweep curves: where their MEAN torque crosses zero. Each curve is trimmed `trim_rad` at its ends and
    loses its saturated samples. A fit of G sin(q - bottom) to the binned mean over everything both curves cover gives gravity and
    a first estimate; the zero is then refined by a straight line through each curve's own samples within +- `window_rad` of the
    estimate (the window clipped to stay symmetric inside the covered angles), averaged, re-centred until it settles.

    WHY refine locally and not take the sine fit's zero (measured 2026-11-28 on the twin of record): the mean is exactly odd about the
    bottom (the plant is symmetric under q -> 2 bottom - q with the velocity reversed, so down(b + x) = -up(b - x)), but it is not a
    sine: presliding friction bends it near the bottom by up to 0.25 N.m. A sine fitted over a window that is not centred on the
    bottom (it is centred on where the pendulum happened to hang) turns that bend into a 0.40 deg error; a line over a window centred
    on the zero cannot, since an odd curve's line through a symmetric window crosses at its centre.

    Friction is half the curves' difference. Returns {"bottom_rad", "sine_bottom_rad", "gravity_nm", "friction_nm", "bins",
    "covered_deg", "window_deg", "samples"} or {"refused": why} (with whatever was measured)."""
    up = [(q, e) for q, e in up if abs(e) < saturated_nm]
    down = [(q, e) for q, e in down if abs(e) < saturated_nm]
    if len(up) < 2 or len(down) < 2:
        return {"refused": f"too few unsaturated sweep samples (up {len(up)}, down {len(down)})"}
    lo = max(min(q for q, _ in up), min(q for q, _ in down)) + trim_rad
    hi = min(max(q for q, _ in up), max(q for q, _ in down)) - trim_rad
    a, b = binned(up, bin_rad, lo, hi), binned(down, bin_rad, lo, hi)
    shared = sorted(set(a) & set(b))
    if len(shared) < min_bins:
        return {"refused": f"the up and down curves share {len(shared)} angle bins, under {min_bins}"}
    rows = [((a[k][0] + b[k][0]) / 2.0, (a[k][1] + b[k][1]) / 2.0, (a[k][1] - b[k][1]) / 2.0) for k in shared]
    # mean torque = G sin(q - bottom) = A sin q + B cos q, A = G cos bottom, B = -G sin bottom
    ss = sum(math.sin(q) ** 2 for q, _, _ in rows)
    cc = sum(math.cos(q) ** 2 for q, _, _ in rows)
    sc = sum(math.sin(q) * math.cos(q) for q, _, _ in rows)
    sy = sum(math.sin(q) * y for q, y, _ in rows)
    cy = sum(math.cos(q) * y for q, y, _ in rows)
    det = ss * cc - sc * sc
    if abs(det) < 1e-12:
        return {"refused": "the sweep's angles do not determine a sine (degenerate fit)"}
    big_a, big_b = (sy * cc - cy * sc) / det, (cy * ss - sy * sc) / det
    out: dict[str, object] = {"sine_bottom_rad": math.atan2(-big_b, big_a), "gravity_nm": math.hypot(big_a, big_b),
                              "friction_nm": sum(f for *_, f in rows) / len(rows), "bins": len(rows),
                              "covered_deg": (math.degrees(lo), math.degrees(hi))}
    estimate = float(out["sine_bottom_rad"])
    if not lo < estimate < hi:
        out["refused"] = (f"the mean torque's zero ({math.degrees(estimate):.2f} deg) is outside the swept angles "
                          f"{math.degrees(lo):.2f}..{math.degrees(hi):.2f} deg: the joint did not hang near its bottom at the start")
        return out
    for _ in range(20):
        half = min(window_rad, estimate - lo, hi - estimate)
        near_up = [(q, e) for q, e in up if abs(q - estimate) <= half]
        near_down = [(q, e) for q, e in down if abs(q - estimate) <= half]
        if len(near_up) < min_samples or len(near_down) < min_samples:
            out["refused"] = (f"too few samples within {math.degrees(half):.2f} deg of the zero (up {len(near_up)}, down "
                              f"{len(near_down)}): the bottom is at the edge of the swept angles")
            return out
        (cu, su), (cd, sd) = straight_line(near_up), straight_line(near_down)
        slope = (su + sd) / 2.0
        if not slope > 0.0:
            out["refused"] = "the mean torque does not rise through the bottom: not gravity (a joint that does not hang?)"
            return out
        moved, estimate = estimate, -((cu + cd) / 2.0) / slope
        if not lo < estimate < hi:
            out["refused"] = f"the refined zero ({math.degrees(estimate):.2f} deg) left the swept angles"
            return out
        if abs(estimate - moved) < 1e-7:
            break
    out.update(bottom_rad=estimate, window_deg=(math.degrees(estimate - half), math.degrees(estimate + half)),
               samples=(len(near_up), len(near_down)))
    return out


def straight_line(rows: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """(intercept, slope) of the least-squares line through (x, y) rows."""
    n = len(rows)
    mx = sum(x for x, _ in rows) / n
    my = sum(y for _, y in rows) / n
    sxx = sum((x - mx) ** 2 for x, _ in rows)
    slope = sum((x - mx) * (y - my) for x, y in rows) / sxx if sxx > 0.0 else 0.0
    return my - slope * mx, slope


def release_zero(releases: Sequence[tuple[int, float, float]], *, min_swing_rad: float) -> dict[str, object]:
    """The bottom from releases (side +1 / -1, released at, came to rest at; rad), by the swing model r = (1 + k) b + side * c - k a
    (module WHY), least squares in ((1 + k) b, c, k). Returns {"bottom_rad", "decay", "band_deg", "used", "dropped", "residual_deg"}
    or {"refused": why}."""
    used = [(s, a, r) for s, a, r in releases if abs(r - a) >= min_swing_rad]
    dropped = [(s, math.degrees(a), math.degrees(r)) for s, a, r in releases if abs(r - a) < min_swing_rad]
    table = tuple((s, math.degrees(a), math.degrees(r)) for s, a, r in releases)
    if len(used) < 3 or {s for s, _, _ in used} != {1, -1}:
        return {"refused": f"{len(used)} of {len(releases)} releases swung, on sides {sorted({s for s, _, _ in used})}: the model "
                           f"needs three, from both sides (released at / rest, deg: {table})", "releases_deg": table}
    # normal equations for x = (u, c, k) in r = u + s c - k a
    rows = [(1.0, float(s), -a, r) for s, a, r in used]
    m = [[sum(p[i] * p[j] for p in rows) for j in range(3)] for i in range(3)]
    v = [sum(p[i] * p[3] for p in rows) for i in range(3)]
    x = solve3(m, v)
    if x is None:
        return {"refused": "the releases do not determine the swing model (degenerate)", "releases_deg": table}
    u, c, k = x
    if not 1.0 + k > 0.1:
        return {"refused": f"the releases give a swing decay k {k:.3f}: not a pendulum coming to rest", "releases_deg": table}
    residual = math.sqrt(sum((u + p[1] * c + p[2] * k - p[3]) ** 2 for p in rows) / len(rows))
    return {"bottom_rad": u / (1.0 + k), "decay": k, "band_deg": math.degrees(c / (1.0 + k)), "used": len(used),
            "dropped": tuple(dropped), "residual_deg": math.degrees(residual), "releases_deg": table}


def solve3(m: list[list[float]], v: list[float]) -> tuple[float, float, float] | None:
    """m x = v for 3x3 m (Cramer's rule); None when singular."""

    def det(a: list[list[float]]) -> float:
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))

    d = det(m)
    if abs(d) < 1e-15:
        return None
    out = []
    for col in range(3):
        swapped = [[v[r] if c == col else m[r][c] for c in range(3)] for r in range(3)]
        out.append(det(swapped) / d)
    return out[0], out[1], out[2]


__all__ = ["ZeroReport", "release_zero", "sweep_zero"]
