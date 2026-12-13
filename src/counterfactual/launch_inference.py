"""Condition on the first free flight and isolated static bounce of a release.

For fixed gravity, drag and contact tick, positions after the bounce are affine
in two velocity increments. Project the observations onto those two directions.
The normal increment is affine in restitution. Sliding and sticking give a
clipped linear response to friction, so each friction interval can be integrated
analytically. Only the other three coordinates need numerical quadrature.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch

from .world_engine import StaticDisk, StaticSegment, apply_intervention


@dataclass(frozen=True)
class Flight:
    position: np.ndarray
    velocity: np.ndarray
    gravity: np.ndarray
    radius: float
    spin: float
    xy: np.ndarray
    free_stop: int
    impact_frame: int | None
    surface: StaticDisk | StaticSegment | None


def _offset(xy, surface):
    """Displacement from the closest point on a capsule centerline."""
    if isinstance(surface, StaticDisk):
        return xy - surface.position
    ab = np.subtract(surface.b, surface.a)
    delta = xy - surface.a
    t = np.clip((delta * ab).sum(-1) / max(ab @ ab, 1e-18), 0, 1)
    return delta - t[..., None] * ab


def flight_window(world, edit, obs, sigma):
    """Censor at the next encounter using noisy positions and known geometry only."""
    scene = apply_intervention(world, edit)
    body = scene.bodies[0]
    xy = np.asarray(obs, dtype=float)[:, 0]
    surfaces = (*scene.bumpers, *scene.segments)
    gaps = [np.linalg.norm(_offset(xy, s), axis=-1) - body.radius - s.radius for s in surfaces]
    gaps.extend(
        np.linalg.norm(xy - obs[:, i], axis=-1) - body.radius - other.radius
        for i, other in enumerate(scene.bodies[1:], 1)
    )
    gaps = np.column_stack(gaps) if gaps else np.full((len(xy), 1), np.inf)
    near = gaps.min(1) < 0.025 + 4 * sigma
    stop = int(np.argmax(near)) if near.any() else len(xy)
    fields = (
        np.asarray(body.position),
        np.asarray(body.velocity),
        np.asarray(scene.gravity),
        body.radius,
        body.angular_velocity,
    )
    # Three-frame differences distinguish the first large impulse from observation
    # noise. Never fit a static impulse to a nearby moving disk.
    jump = (xy[6:] - 2 * xy[3:-3] + xy[:-6]) * 20 - np.asarray(scene.gravity) / 20
    size = np.linalg.norm(jump, axis=-1)
    peaks = np.flatnonzero(near[3:-3] & (size > max(0.55, 3.6 * np.sqrt(6) * sigma * 20)))
    if len(peaks):
        start = peaks[0]
        k = int(start + np.argmax(size[start : start + 3]) + 3)
        index = int(np.argmin(gaps[k]))
        if index < len(surfaces) and gaps[k, index] < 0.04 + 3 * sigma and k >= 5:
            # Stop before a second surface, a disk, or a return to the same surface.
            end = min(len(xy), k + 16)
            other = np.delete(gaps, index, axis=1)
            departed = False
            for f in range(k + 1, end):
                gap = gaps[f, index]
                if np.any(other[f] < 0.022 + 3 * sigma) or (departed and gap < 3 * sigma):
                    end = f
                    break
                departed |= gap > 0.02 + 3 * sigma
            if end >= k + 4:
                return Flight(*fields, xy[:end], min(stop, k - 1), k, surfaces[index])
    return Flight(*fields, xy[:stop], stop, None, None)


def _basis(ticks, drag, hz):
    """Exact velocity and acceleration coefficients for drift-then-kick positions."""
    n, d = np.broadcast_arrays(np.asarray(ticks, float), np.asarray(drag, float))
    decrement = -np.expm1(-d / hz)
    safe = np.where(decrement == 0, 1, decrement)
    first = -np.expm1(-n * d / hz) / safe
    second = (n - first) / safe
    small = decrement < 1e-7
    if small.any():
        # The binomial sums avoid cancellation as drag tends to zero.
        a = n[small]
        b = a * (a - 1) / 2
        c = b * (a - 2) / 3
        h = decrement[small]
        first = np.array(first)
        second = np.array(second)
        first[small] = a - h * (b - h * c)
        second[small] = b - h * (c - h * c * (a - 3) / 4)
    return first / hz, second / (hz * hz)


def _free(flight, ticks, gravity, drag, hz):
    a, b = _basis(ticks, drag, hz)
    return flight.position + a[..., None] * flight.velocity + (b * gravity)[..., None] * flight.gravity


def _nodes(center, sd, bounds, count):
    """Midpoint quadrature near the conditional mode, respecting prior boundaries."""
    center = np.clip(center, *bounds)
    lo = np.maximum(bounds[0], center - 5 * sd)
    hi = np.minimum(bounds[1], center + 5 * sd)
    width = (hi - lo) / count
    return lo[:, None] + width[:, None] * (np.arange(count) + 0.5), width


def _environment(flights, prior, sigma, hz, counts):
    # Conditional on drag, gravity is a one-dimensional linear regression with
    # a known release state. Use its curvature to place the quadrature nodes.
    d_min, d_max = prior["air_drag"]
    d = d_min + (d_max - d_min) * (np.arange(counts[0]) + 0.5) / counts[0]
    xx = np.zeros_like(d)
    xy = np.zeros_like(d)
    for drop in flights:
        ticks = np.arange(drop.free_stop) * (hz // 60)
        a, b = _basis(ticks, d[:, None], hz)
        signal = b[..., None] * drop.gravity
        residual = drop.xy[: drop.free_stop] - drop.position - a[..., None] * drop.velocity
        xx += (signal * signal).sum((1, 2))
        xy += (signal * residual).sum((1, 2))
    xx = np.maximum(xx, 1e-24)
    g, width = _nodes(xy / xx, sigma / np.sqrt(xx), prior["gravity_scale"], counts[1])
    return g.ravel(), np.repeat(d, counts[1]), np.repeat(np.log(width), counts[1])


def _impact(drop, g, d, hz):
    """Bracket the incoming crossing near the observed kink, then resolve its tick."""
    surface = drop.surface
    radius = surface.radius + drop.radius
    sub = hz // 60
    step = max(1, sub // 4)
    grid = np.arange((drop.impact_frame - 2) * sub, (drop.impact_frame + 2) * sub + 1, step)

    def inside(t, gravity, drag):
        delta = _offset(_free(drop, t, gravity, drag, hz), surface)
        return (delta * delta).sum(-1) <= radius**2

    hits = inside(grid, g[:, None], d[:, None])
    right = grid[hits.argmax(1)]
    left = right - step
    while step > 1:
        mid = (left + right) // 2
        ok = inside(mid, g, d)
        right = np.where(ok, mid, right)
        left = np.where(ok, left, mid)
        step = (step + 1) // 2
    offset = _offset(_free(drop, right, g, d, hz), surface)
    normal = offset / np.maximum(np.linalg.norm(offset, axis=-1, keepdims=True), 1e-12)
    tangent = np.column_stack((-normal[:, 1], normal[:, 0]))
    a, _ = _basis(right - 1, d, hz)
    before = np.exp(-d * (right - 1) / hz)[:, None] * drop.velocity + (a * g)[:, None] * drop.gravity
    unconstrained = before * np.exp(-d / hz)[:, None] + g[:, None] * drop.gravity / hz
    incoming = (before * normal).sum(1)
    slip = (unconstrained * tangent).sum(1) - drop.spin * drop.radius * np.exp(-d * right / hz)
    valid = hits.any(1) & ~hits[:, 0] & (incoming < 0)
    return right, normal, tangent, incoming, (unconstrained * normal).sum(1), slip, valid


def _project(drop, g, d, hz, sigma):
    ticks = np.arange(len(drop.xy)) * (hz // 60)
    residual = drop.xy - _free(drop, ticks, g[:, None], d[:, None], hz)
    if drop.surface is None:
        return (residual**2).sum((1, 2)), None
    tick, normal, tangent, vn, free_vn, slip, valid = _impact(drop, g, d, hz)
    gain, _ = _basis(np.maximum(0, ticks - tick[:, None]), d[:, None], hz)
    gram = np.maximum((gain**2).sum(1), 1e-24)
    jump = np.einsum("kt,ktd->kd", gain, residual) / gram[:, None]
    orthogonal = residual - gain[..., None] * jump[:, None, :]
    rss = np.where(valid, (orthogonal**2).sum((1, 2)), np.inf)
    return rss, {
        "precision": gram / sigma**2,
        "slope": -vn * drop.surface.material.restitution,
        "intercept": -free_vn,
        "normal": (jump * normal).sum(1),
        "tangent": -(jump * tangent).sum(1) * np.sign(slip),
        "cap": abs(slip) / 3,
        "friction": drop.surface.material.friction,
    }


def _cdf(x):
    return 0.5 * torch.erfc(torch.from_numpy(-x / np.sqrt(2))).numpy()


def _quantile(p):
    return torch.special.ndtri(
        torch.from_numpy(np.clip(p, np.finfo(float).tiny, np.nextafter(1.0, 0.0)))
    ).numpy()


def _friction_law(terms, e, bounds):
    """Integrate the shared friction coefficient between all stick/slide kinks."""
    pieces, corners = [], []
    for term in terms:
        slope = term["friction"] * np.maximum(0, term["intercept"][:, None] + term["slope"][:, None] * e)
        cap, obs = term["cap"][:, None], term["tangent"][:, None]
        corners.append(np.clip(cap / np.maximum(slope, 1e-30), *bounds))
        pieces.append((slope, cap, obs, term["precision"][:, None]))
    edges = [np.full_like(e, bounds[0]), *np.sort(corners, axis=0), np.full_like(e, bounds[1])]
    laws = []
    for lo, hi in pairwise(edges):
        mid = (lo + hi) / 2
        precision = np.zeros_like(e)
        numerator = np.zeros_like(e)
        for slope, cap, obs, weight in pieces:
            linear = np.where(slope * mid < cap, slope, 0)
            precision += weight * linear**2
            numerator += weight * linear * obs
        flat = precision <= 1e-18
        center = numerator / np.where(flat, 1, precision)
        sd = 1 / np.sqrt(np.where(flat, 1, precision))
        loss = np.zeros_like(e)
        for slope, cap, obs, weight in pieces:
            fitted = np.where(slope * mid < cap, slope * center, cap)
            loss += weight * (obs - fitted) ** 2
        # Use reflection in the positive normal tail to reduce cancellation.
        sign = np.where(mid > center, -1, 1)
        a, b = (lo - center) * sign / sd, (hi - center) * sign / sd
        p0 = _cdf(np.minimum(a, b))
        dp = _cdf(np.maximum(a, b)) - p0
        area = np.where(flat, hi - lo, np.sqrt(2 * np.pi) * sd * dp)
        with np.errstate(divide="ignore"):
            log_mass = np.log(area) - 0.5 * loss
        laws.append((log_mass, flat, lo, hi, center, sign * sd, p0, dp))
    return laws


@dataclass(frozen=True)
class LaunchPosterior:
    """Finite mixture over (gravity, drag, restitution) and conditional friction."""

    points: np.ndarray
    weights: np.ndarray
    stops: tuple[int, ...]
    impacts: tuple[str | None, ...]
    fallback: bool

    def sample(self, rng, count):
        # Stratify the mixture CDF. Shuffle to avoid coupling it to the mass draws.
        if count < 1:
            raise ValueError("Expected at least one launch draw")
        u = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(u)
        rows = np.minimum(np.searchsorted(np.cumsum(self.weights), u), len(self.weights) - 1)
        g, d, e, flat, lo, hi, center, scale, p0, dp = self.points[rows].T
        r = rng.random(count)
        mu = np.where(flat, lo + r * (hi - lo), center + scale * _quantile(p0 + r * dp))
        return np.column_stack((g, d, e, np.clip(mu, lo, hi)))


def infer_launch(world, observations, prior, sigma=0.004, *, hz=1920, counts=(64, 21, 19)):
    """Infer the four release parameters from any number of noisy 60 Hz tracks."""
    if not observations or not np.isfinite(sigma) or sigma <= 0 or hz < 60 or hz % 60:
        raise ValueError("Expected observations, positive noise and an integral number of ticks per frame")
    if len(counts) != 3 or any(k <= 0 for k in counts):
        raise ValueError("Expected three positive quadrature counts")
    for _, xy in observations:
        if xy.ndim != 3 or xy.shape[1:] != (world.n_bodies, 2) or len(xy) < 5 or not np.isfinite(xy).all():
            raise ValueError("Expected finite (frames, disks, 2) position tracks")
    flights = [flight_window(world, edit, xy, sigma) for edit, xy in observations]
    g, d, log_volume = _environment(flights, prior, sigma, hz, counts)
    terms = []
    rss = np.zeros_like(g)
    for drop in flights:
        error, term = _project(drop, g, d, hz, sigma)
        rss += error
        if term is not None:
            terms.append(term)
    # An unresolved contact or another impulse in a short window invalidates
    # the isolated-bounce model. Fall back to free-flight evidence in that case.
    fallback = bool(terms and rss.min() > 4 * sigma**2 * sum(2 * len(f.xy) for f in flights))
    if fallback:
        terms = []
        rss.fill(0)
        for drop in flights:
            ticks = np.arange(drop.free_stop) * (hz // 60)
            residual = drop.xy[: drop.free_stop] - _free(drop, ticks, g[:, None], d[:, None], hz)
            rss += (residual**2).sum((1, 2))
    log_base = log_volume - rss / (2 * sigma**2)
    if terms:
        precision = sum(t["precision"] * t["slope"] ** 2 for t in terms)
        numerator = sum(t["precision"] * t["slope"] * (t["normal"] - t["intercept"]) for t in terms)
        precision = np.maximum(precision, 1e-24)
        e, width = _nodes(numerator / precision, 1 / np.sqrt(precision), prior["restitution"], counts[2])
        score = np.broadcast_to((log_base + np.log(width))[:, None], e.shape).copy()
        for t in terms:
            delta = t["intercept"][:, None] + t["slope"][:, None] * e - t["normal"][:, None]
            score -= 0.5 * t["precision"][:, None] * delta**2
    else:
        e, width = _nodes(np.zeros_like(g), np.ones_like(g), prior["restitution"], counts[2])
        score = (log_base + np.log(width))[:, None]
    laws = _friction_law(terms, e, prior["friction"])
    log_w = np.stack([score + law[0] for law in laws])
    peak = log_w.max()
    if not np.isfinite(peak):
        raise ValueError("No support for launch parameters inside the declared prior")
    rows, weights = [], []
    for law, lw in zip(laws, log_w, strict=True):
        i, j = np.nonzero(lw >= peak - 35)
        rows.append(np.column_stack((g[i], d[i], e[i, j], *(x[i, j] for x in law[1:]))))
        weights.append(np.exp(lw[i, j] - peak))
    weights = np.concatenate(weights)
    return LaunchPosterior(
        np.vstack(rows),
        weights / weights.sum(),
        tuple(f.free_stop if fallback else len(f.xy) for f in flights),
        tuple(f.surface.id if f.surface and not fallback else None for f in flights),
        fallback,
    )
