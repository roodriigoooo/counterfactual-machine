"""A censored first opportunity with deterministic contact or bypass per physical draw.

A large turn in a noisy release can be a second impact. Identify a preceding
close pass without looking at simulator callbacks. Fit the same observed
frames for hypotheses that touch the obstacle and those that miss it.
"""

from dataclasses import dataclass, replace

import numpy as np

from .conditional_launch import _conditional, _design, _drag, _incoming
from .launch_inference import (
    Flight,
    LaunchPosterior,
    _free,
    _friction_law,
    _impact,
    _offset,
    _project,
    flight_window,
)
from .world_engine import apply_intervention


@dataclass(frozen=True)
class Opportunity:
    baseline: Flight
    candidate: Flight
    earlier: bool

    def window(self, mode):
        if mode in ("turn", "nullable"):
            return self.baseline
        if mode == "first":
            return self.candidate
        if mode == "censor":
            return free_prefix(self.candidate) if self.earlier else self.baseline
        raise ValueError("Unknown contact hypothesis")


def free_prefix(drop):
    return replace(drop, xy=drop.xy[: drop.free_stop], surface=None, impact_frame=None)


def identify(world, edit, xy, sigma):
    """Find an earlier static opportunity separated from the detected turn.

    Keep the frames strictly before that turn in both branches. The measured
    closest approach only selects the window, never the collision label.
    """
    f = flight_window(world, edit, xy, sigma)
    if f.surface is None:
        return Opportunity(f, f, False)
    scene = apply_intervention(world, edit)
    k = f.impact_frame
    alternatives = []
    for surface in (*scene.bumpers, *scene.segments):
        if surface.id == f.surface.id:
            continue
        clearance = np.linalg.norm(_offset(f.xy[:k], surface), axis=1) - f.radius - surface.radius
        # Local minima must be interior, before the large turn, and within
        # three sensor standard deviations of the obstacle.
        for i in range(3, k - 1):
            if clearance[i - 1] >= clearance[i] <= min(3 * sigma, clearance[i + 1]):
                alternatives.append((i, clearance[i], surface.id, surface))
                break
    if not alternatives:
        return Opportunity(f, f, False)
    i, _, _, surface = min(alternatives, key=lambda x: x[:3])
    candidate = replace(f, xy=f.xy[:k], free_stop=min(i - 1, f.free_stop), impact_frame=i, surface=surface)
    return Opportunity(f, candidate, True)


def branch_project(drop, g, d, hz, sigma, nullable):
    """A bypass uses free flight and supplies zero material precision."""
    error, term = _project(drop, g, d, hz, sigma)
    if term is None:
        return error, None, np.zeros(len(g), bool)
    hit = np.isfinite(error)
    if nullable and drop.impact_frame + 2 >= len(drop.xy):
        # An event after the censored window cannot have contributed yet.
        tick = _impact(drop, g, d, hz)[0]
        hit &= tick <= (len(drop.xy) - 1) * (hz // 60)
    if nullable and not hit.all():
        ticks = np.arange(len(drop.xy)) * (hz // 60)
        miss = ~hit
        residual = drop.xy - _free(drop, ticks, g[miss, None], d[miss, None], hz)
        error[miss] = np.square(residual).sum((1, 2))
        # Remove both the material terms and artificial stick/slide splits.
        term["precision"][miss] = 0.0
        term["cap"][miss] = 0.0
    return error, term, hit


def resolve(opportunities, prior, sigma, *, mode, seed, count=1024, hz=1920):
    """Return the joint launch distribution plus each window's inferred hit mass.

    Compare the same scrambled coordinates for all competing window rules.
    A failed global fit uses the incoming flights only. Do not compare normalizers
    across differently censored windows.
    """
    if not opportunities or not np.isfinite(sigma) or sigma <= 0 or hz < 60 or hz % 60:
        raise ValueError("Expected observed windows, positive noise and a valid clock")
    windows = [o.window(mode) for o in opportunities]
    ud, ug, ue = _design(count, seed).T
    d, vd = _drag(ud, windows, prior, hz, sigma)
    xx, xy, _ = _incoming(windows, d, hz, sigma)
    g, vg = _conditional(ug, xx, xy, prior["gravity_scale"])
    nullable = mode in ("nullable", "first")
    rows = [branch_project(f, g, d, hz, sigma, nullable) for f in windows]
    cost = sum(r[0] for r in rows)
    terms = [r[1] for r in rows if r[1] is not None]
    fallback = bool(terms and cost.min() > 4 * sigma**2 * sum(2 * len(f.xy) for f in windows))
    if fallback:
        windows = [free_prefix(f) for f in windows]
        cost = sum(_project(f, g, d, hz, sigma)[0] for f in windows)
        terms = []
    xx, xy = np.zeros((2, count))
    for t in terms:
        xx += t["precision"] * t["slope"] ** 2
        xy += t["precision"] * t["slope"] * (t["normal"] - t["intercept"])
    e, ve = _conditional(ue, xx, xy, prior["restitution"])
    logw = vd + vg + ve - cost / (2 * sigma**2)
    for t in terms:
        logw -= 0.5 * t["precision"] * (t["intercept"] + t["slope"] * e - t["normal"]) ** 2
    pieces = _friction_law(terms, e[:, None], prior["friction"])
    component = np.stack([logw + piece[0][:, 0] for piece in pieces])
    peak = component.max()
    if not np.isfinite(peak):
        raise ArithmeticError("No finite launch support")
    # Sum the analytic friction intervals before marginalizing the route.
    weights = np.where(component >= peak - 35, np.exp(component - peak), 0.0)
    weights /= weights.sum()
    hit_mass = weights.sum(0) @ np.column_stack([r[2] for r in rows])
    parameters = []
    for piece, w in zip(pieces, weights, strict=True):
        active = w > 0
        parameters.append(
            np.column_stack((g[active], d[active], e[active], *(v[active, 0] for v in piece[1:])))
        )
    posterior = LaunchPosterior(
        np.vstack(parameters),
        weights[weights > 0],
        tuple(len(f.xy) for f in windows),
        tuple(f.surface.id if f.surface else None for f in windows),
        fallback,
    )
    return posterior, (np.zeros(len(windows)) if fallback else hit_mass)
