"""Continuous, importance-corrected quadrature for the isolated launch model.

Use a scrambled cube for drag, gravity and restitution. The incoming flight
supplies a proposal for the first two coordinates. Conditional projection of
the jump supplies the third. Friction is still integrated analytically.
"""

from functools import lru_cache

import numpy as np
import torch

from .launch_inference import (
    LaunchPosterior,
    _basis,
    _cdf,
    _friction_law,
    _project,
    _quantile,
    flight_window,
    infer_launch,
)


@lru_cache(maxsize=8)
def _design(count, seed):
    if count < 2 or count & (count - 1):
        raise ValueError("Use a power of two for the integration rule")
    sampler = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed)
    u = sampler.draw_base2(count.bit_length() - 1, dtype=torch.float64).numpy()
    u.setflags(write=False)
    return u


def _incoming(flights, drag, hz, sigma):
    """Sufficient statistics in gravity at fixed drag using the incoming window only."""
    xx, xy, yy = np.zeros((3, len(drag)))
    for drop in flights:
        ticks = np.arange(drop.free_stop) * (hz // 60)
        a, b = _basis(ticks, drag[:, None], hz)
        y = drop.xy[: drop.free_stop] - drop.position - a[..., None] * drop.velocity
        xx += np.sum(b * b, axis=1) * (drop.gravity @ drop.gravity)
        xy += (b * (y @ drop.gravity)).sum(1)
        yy += (y * y).sum((1, 2))
    return xx / sigma**2, xy / sigma**2, yy / sigma**2


def _conditional(u, xx, xy, bounds):
    """Return a bounded conditional draw and its log inverse proposal density.

    Clipping the Gaussian center, or switching to a flat proposal when no
    linear information is available, affects efficiency only. The likelihood
    in the subsequent update is always the original, unclipped one.
    """
    lo, hi = bounds
    flat = xx * (hi - lo) ** 2 < 1e-10
    precision = np.where(flat, 1, xx)
    center = np.clip(xy / precision, lo, hi)
    scale = 1 / np.sqrt(precision)
    p = _cdf((lo - center) / scale)
    span = _cdf((hi - center) / scale) - p
    z = _quantile(p + u * span)
    x = np.clip(center + scale * z, lo, hi)
    log_volume = np.log(span * np.sqrt(2 * np.pi) * scale) + 0.5 * z**2
    return np.where(flat, lo + (hi - lo) * u, x), np.where(flat, np.log(hi - lo), log_volume)


def _drag(u, flights, prior, hz, sigma, *, cells=64):
    """Defensive histogram proposal with a piecewise-linear inverse CDF."""
    low, high = prior["air_drag"]
    width = (high - low) / cells
    pilot = low + width * (np.arange(cells) + 0.5)
    xx, xy, yy = _incoming(flights, pilot, hz, sigma)
    a, b = prior["gravity_scale"]
    if np.max(xx) * (b - a) ** 2 < 1e-10:
        return low + u * (high - low), np.full_like(u, np.log(high - low))
    xx = np.maximum(xx, 1e-24)
    mean = xy / xx
    sign = np.where(mean < (a + b) / 2, -1, 1)
    mass = abs(_cdf((b - mean) * np.sqrt(xx) * sign) - _cdf((a - mean) * np.sqrt(xx) * sign))
    log_p = -0.5 * (yy - mean * xy) + np.log(np.maximum(mass, 1e-300)) - 0.5 * np.log(xx)
    prob = np.exp(log_p - log_p.max())
    prob = 0.99 * prob / prob.sum() + 0.01 / cells
    cdf = np.r_[0, np.cumsum(prob)]
    index = np.clip(np.searchsorted(cdf, u, side="right") - 1, 0, cells - 1)
    d = low + width * (index + (u - cdf[index]) / prob[index])
    return d, np.log(width / prob[index])


def conditional_launch(
    world, observations, prior, sigma=0.004, *, hz=1920, count=1024, seed=73101, design="sobol"
):
    """Approximate the same prefix law with a continuous three-dimensional design.

    'random' replaces the low-discrepancy design by iid points.
    'uniform_drag' keeps Sobol and switches off the incoming drag proposal.
    All three rules use the exact likelihood divided by the proposal.
    """
    if not observations or not np.isfinite(sigma) or sigma <= 0 or hz < 60 or hz % 60:
        raise ValueError("Expected observations, positive noise and integral ticks per frame")
    for _, xy in observations:
        if xy.ndim != 3 or xy.shape[1:] != (world.n_bodies, 2) or len(xy) < 5 or not np.isfinite(xy).all():
            raise ValueError("Expected finite (frames, disks, 2) position tracks")
    if design not in ("sobol", "random", "uniform_drag"):
        raise ValueError("Unknown integration rule")
    flights = [flight_window(world, edit, xy, sigma) for edit, xy in observations]
    points = np.random.default_rng(seed).random((count, 3)) if design == "random" else _design(count, seed)
    ud, ug, ue = points.T
    if design == "uniform_drag":
        a, b = prior["air_drag"]
        d, vd = a + ud * (b - a), np.full_like(ud, np.log(b - a))
    else:
        d, vd = _drag(ud, flights, prior, hz, sigma)
    xx, xy, _ = _incoming(flights, d, hz, sigma)
    g, vg = _conditional(ug, xx, xy, prior["gravity_scale"])

    rss = np.zeros(count)
    terms = []
    for drop in flights:
        error, term = _project(drop, g, d, hz, sigma)
        rss += error
        if term is not None:
            terms.append(term)
    if terms and rss.min() > 4 * sigma**2 * sum(2 * len(f.xy) for f in flights):
        return infer_launch(world, observations, prior, sigma, hz=hz)
    precision = np.zeros(count)
    numerator = np.zeros(count)
    for term in terms:
        precision += term["precision"] * term["slope"] ** 2
        numerator += term["precision"] * term["slope"] * (term["normal"] - term["intercept"])
    e, ve = _conditional(ue, precision, numerator, prior["restitution"])
    score = vd + vg + ve - rss / (2 * sigma**2)
    for t in terms:
        delta = t["intercept"] + t["slope"] * e - t["normal"]
        score -= 0.5 * t["precision"] * delta**2
    laws = _friction_law(terms, e[:, None], prior["friction"])
    log_w = np.stack([score + law[0][:, 0] for law in laws])
    peak = log_w.max()
    if not np.isfinite(peak):
        return infer_launch(world, observations, prior, sigma, hz=hz)
    rows, weights = [], []
    for law, lw in zip(laws, log_w, strict=True):
        i = np.flatnonzero(lw >= peak - 35)
        rows.append(np.column_stack((g[i], d[i], e[i], *(x[i, 0] for x in law[1:]))))
        weights.append(np.exp(lw[i] - peak))
    weights = np.concatenate(weights)
    return LaunchPosterior(
        np.vstack(rows),
        weights / weights.sum(),
        tuple(len(f.xy) for f in flights),
        tuple(f.surface.id if f.surface else None for f in flights),
        False,
    )
