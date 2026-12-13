"""Hindsight limits for fixed response atoms, rank laws and a fixed decision cutoff.

These calculations require outcomes and never run inside the planner.
"""

import numpy as np

from .predictive_weights import simplex_minimum


def support_loss(support, target):
    """Minimum CRPS over all reweightings, in the units of the input.

    Outside the support it is the distance to the endpoint. In an interior
    gap (a,b), least squares projects the observed step onto the constant
    (b-y)/(b-a). All other intervals reproduce the step exactly.
    """
    x, y = np.asarray(support, float), np.asarray(target, float)
    if (
        x.ndim != 2
        or min(x.shape) == 0
        or y.shape != x.shape[:1]
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected one finite support and target per command")
    left = x.min(1)
    right = x.max(1)
    bounded = np.clip(y, left, right)
    low = np.where(x <= bounded[:, None], x, -np.inf).max(1)
    high = np.where(x >= bounded[:, None], x, np.inf).min(1)
    interior = np.divide(
        (bounded - low) * (high - bounded), high - low, out=np.zeros_like(y), where=high > low
    )
    return abs(y - bounded), interior


def rank_loss(rep, target):
    """Least attainable CRPS within the eight rank laws, in mm.

    The bound on the raw objective follows from convexity and linear
    minimization over a simplex. A small positive ridge stabilizes the
    solve in the common case of coincident forecast atoms.
    """
    err = rep.support - target[:, None]
    mag = abs(err)
    overlap = np.minimum(mag[:, :, None], mag[:, None, :])
    overlap[(err[:, :, None] < 0) != (err[:, None, :] < 0)] = 0
    gram = ((rep.basis.transpose(0, 2, 1) @ overlap) @ rep.basis) * 1000
    scores, gaps = [], []
    for g in gram:
        weight = simplex_minimum(g, 1e-6)
        value = weight @ g @ weight
        gap = max(0, 2 * (value - (g @ weight).min()))
        if gap > 1e-5:
            raise ArithmeticError("Hindsight calculation lacks an optimality certificate")
        scores.append(value)
        gaps.append(gap)
    return np.asarray(scores), np.asarray(gaps)


def best_lower(mean, variance, q, floor):
    """Maximum lower bound over any convex mixture of the supplied laws.

    At fixed mean, minimum second moment is a linear program with two
    equalities. An optimum has at most two components. For a pair, the SD
    is concave along its line segment. Outside the SD floor the objective
    is convex, so only endpoints and floor crossings need evaluation.

    Of the two possible crossings, an interior maximizer requires a
    low-mean endpoint below the SD floor and a high-mean endpoint above.
    Otherwise an endpoint is at least as good. Use the stable smaller root.
    """
    m, v = np.asarray(mean, float), np.asarray(variance, float)
    if (
        m.ndim != 2
        or min(m.shape) == 0
        or m.shape != v.shape
        or (v < 0).any()
        or not np.isfinite(m).all()
        or not np.isfinite(v).all()
        or not np.isfinite([q, floor]).all()
        or q < 0
        or floor <= 0
    ):
        raise ValueError("Require finite component moments, nonnegative cutoff and positive spread floor")
    best = (m - q * np.maximum(floor, np.sqrt(v))).max(1)
    delta = m[:, None, :] - m[:, :, None]
    vi, vj = np.broadcast_arrays(v[:, :, None], v[:, None, :])
    valid = (delta > 0) & (vi < floor**2) & (vj > floor**2)
    row, _, _ = np.nonzero(valid)
    d = delta[valid]
    b = (vj - vi)[valid] + d**2
    a = floor**2 - vi[valid]
    mix = 2 * a / (b + np.sqrt(np.maximum(0, b * b - 4 * a * d**2)))
    bottom = np.broadcast_to(m[:, :, None], delta.shape)[valid]
    np.maximum.at(best, row, bottom + mix * d - q * floor)
    return best


def limits(rep, target, coefficient, cutoff, floor):
    """Split the score into nested restrictions and compute best fixed-cutoff margins."""
    y = np.asarray(target, float)
    out, inside = support_loss(rep.support, y)
    direct = sum(support_loss(rep.direct, y))
    projected = sum(support_loss(rep.projection, y))
    rank, gap = rank_loss(rep, y)
    law = rep.predict(coefficient)
    fitted = 1000 * law.crps(y)
    unrestricted = 1000 * (out + inside)
    if np.any(rank < unrestricted - 1e-5) or np.any(fitted < rank - 1e-5):
        raise ArithmeticError("Nested forecast families are inconsistent")
    components = np.stack((out * 1000, inside * 1000, rank - unrestricted, fitted - rank), axis=1)
    mean = np.einsum("akr,ak->ar", rep.basis, rep.support)
    v = (rep.basis * (rep.support[:, :, None] - mean[:, None, :]) ** 2).sum(1)
    best = best_lower(mean, v, cutoff, floor)
    unrestricted_lower = rep.support.max(1) - cutoff * floor
    mu, sd = law.moments(floor)
    if (mu - cutoff * sd > best + 1e-10).any() or (best > unrestricted_lower + 1e-10).any():
        raise ArithmeticError("Nested decision limits are inconsistent")
    return {
        "components_mm": components.tolist(),
        "max_gap_mm": float(gap.max()),
        "floor_direct_mm": (1000 * direct).tolist(),
        "floor_filtered_mm": (1000 * projected).tolist(),
        "max_support_m": rep.support.max(1).tolist(),
        "unrestricted_lower_m": unrestricted_lower.tolist(),
        "rank_lower_m": best.tolist(),
        "forecast_lower_m": (mu - cutoff * sd).tolist(),
    }
