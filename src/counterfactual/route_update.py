"""Preserve early route probabilities, then condition within each route.

The first possible impact depends on gravity and drag but not on the
material response. Each environmental point belongs to exactly one joint
route over the observed releases. Only bypass points use the later turn.
"""

from dataclasses import dataclass

import numpy as np

from .conditional_launch import _conditional, _design, _drag, _incoming
from .launch_inference import LaunchPosterior, _friction_law
from .launch_opportunity import branch_project, resolve


@dataclass(frozen=True)
class ResponseLaw:
    """Marginal material law. A single common masked prefix no longer exists."""

    points: np.ndarray
    weights: np.ndarray

    def sample(self, rng, count):
        return LaunchPosterior(self.points, self.weights, (), (), False).sample(rng, count)


@dataclass(frozen=True)
class Continuation:
    short: ResponseLaw
    continued: ResponseLaw
    hard: ResponseLaw
    routes: np.ndarray  # joint touch indicators at the flagged opportunities
    probabilities: np.ndarray
    indices: tuple[int, ...]  # columns of routes correspond to these releases
    extra_points: int
    fallback: bool


@dataclass(frozen=True)
class _Components:
    # Matrix axes are analytic friction intervals and environmental points.
    log_mass: np.ndarray
    restitution: np.ndarray
    pieces: list

    def materialize(self, g, d, weights):
        chunks = []
        for piece, w in zip(self.pieces, weights, strict=True):
            active = w > 0
            chunks.append(
                np.column_stack(
                    (g[active], d[active], self.restitution[active], *(v[active, 0] for v in piece[1:]))
                )
            )
        return ResponseLaw(np.vstack(chunks), weights[weights > 0])


def _components(rows, prior, sigma, log_volume, u):
    """Compute the restitution proposal and analytic friction law at fixed g,d."""
    xx, xy = np.zeros((2, len(u)))
    logw = log_volume - sum(cost for cost, _ in rows) / (2 * sigma**2)
    terms = [term for _, term in rows if term is not None]
    for term in terms:
        dx = term["precision"] * term["slope"]
        xx += dx * term["slope"]
        xy += dx * (term["normal"] - term["intercept"])
    e, volume = _conditional(u, xx, xy, prior["restitution"])
    logw += volume
    for t in terms:
        delta = t["intercept"] + t["slope"] * e - t["normal"]
        logw -= 0.5 * t["precision"] * delta**2
    pieces = _friction_law(terms, e[:, None], prior["friction"])
    return _Components(np.stack([logw + p[0][:, 0] for p in pieces]), e, pieces)


def _extend(window, row, hit, g, d, hz, sigma):
    """Replace a short free-flight likelihood. Never count its frames twice."""
    selected = ~hit
    if not selected.any():
        return row
    error, term = row
    full, late, _ = branch_project(window.baseline, g[selected], d[selected], hz, sigma, True)
    # Material friction can differ between the two surfaces. Broadcast the
    # scalar as a column to match the analytic friction integration.
    merged = {}
    for key, value in term.items():
        if key == "friction":
            merged[key] = np.where(hit, value, late[key])[:, None]
        else:
            merged[key] = value.copy()
            merged[key][selected] = late[key]
    cost = error.copy()
    cost[selected] = full
    return cost, merged


def _mass(log_mass):
    peak = log_mass.max()
    if not np.isfinite(peak):
        raise ArithmeticError("No finite support for contact-conditioned update")
    mass = np.where(log_mass >= peak - 35, np.exp(log_mass - peak), 0.0)
    return mass / mass.sum()


def preserve_routes(early, log_extended, group, count):
    """Project onto fixed group masses by normalizing within each group.

    A separate maximum per group keeps low evidence from erasing a route.
    Arrays include multiple friction intervals per environment point.
    """
    mass = np.bincount(group, weights=early.sum(0), minlength=count)
    result = np.zeros_like(early)
    for i in np.flatnonzero(mass):
        active = group == i
        result[:, active] = mass[i] * _mass(log_extended[:, active])
    best = np.argmax(mass)
    hard = result * (group == best)[None, :] / mass[best]
    return mass, result, hard


def continue_launch(opportunities, prior, sigma, *, seed, count=1024, hz=1920):
    """One set of Sobol points, at most one refinement per ambiguous release.

    The joint branch probabilities come only from windows that precede the
    strong later turns. Unflagged releases may use their complete windows.
    """
    if not opportunities or sigma <= 0 or not np.isfinite(sigma) or hz < 60 or hz % 60:
        raise ValueError("Expected windows, finite positive noise and a valid clock")
    flagged = tuple(i for i, o in enumerate(opportunities) if o.earlier)

    def common(mode):
        p, _ = resolve(opportunities, prior, sigma, mode=mode, seed=seed, count=count, hz=hz)
        law = ResponseLaw(p.points, p.weights)
        return Continuation(law, law, law, np.zeros((1, 0), bool), np.ones(1), (), 0, p.fallback)

    if not flagged:
        return common("nullable")
    windows = [o.candidate for o in opportunities]
    ud, ug, ue = _design(count, seed).T
    d, vd = _drag(ud, windows, prior, hz, sigma)
    xx, xy, _ = _incoming(windows, d, hz, sigma)
    g, vg = _conditional(ug, xx, xy, prior["gravity_scale"])
    fits = [branch_project(f, g, d, hz, sigma, True) for f in windows]
    if sum(cost for cost, _, _ in fits).min() > 4 * sigma**2 * sum(2 * len(f.xy) for f in windows):
        return common("first")
    codes = np.column_stack([fits[i][2] for i in flagged])
    patterns, group = np.unique(codes, axis=0, return_inverse=True)
    group = group.ravel()
    original = [(cost, term) for cost, term, _ in fits]
    short = _components(original, prior, sigma, vd + vg, ue)
    early = _mass(short.log_mass)
    extended = list(original)
    for j in flagged:
        extended[j] = _extend(opportunities[j], original[j], fits[j][2], g, d, hz, sigma)
    final = _components(extended, prior, sigma, vd + vg, ue)
    mass, corrected, hard = preserve_routes(early, final.log_mass, group, len(patterns))
    return Continuation(
        short.materialize(g, d, early),
        final.materialize(g, d, corrected),
        final.materialize(g, d, hard),
        patterns,
        mass,
        flagged,
        int((~codes).sum()),
        False,
    )
