"""Prune a command before simulating every world at an execution offset.

Missing trajectories have no assumed distance bound. They receive +infinity
in an optimistic distribution. A change of probability measure with zero
weight on those atoms can still certify a rejection. The final decision
continues to use the original, fully evaluated finite law.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .lazy_ranks import _optimistic, checked_matrix
from .lazy_repair import score_bound
from .paired_response import slope
from .response_ranks import RANKS, Encoding, Marginals, encode, order_basis


def partial_envelope(weights, original, measured, edited, unchanged, seen, matrix, shrink, drift):
    """An upper law for every completion, including unobserved corners.

    Arrays have axes (world, offset, receiver). Unseen entries may be
    arbitrarily large. Only a complete column can determine the projection
    slope across worlds. Else use the better endpoint of [0, 1] for *each*
    receiver in each world, independently.
    """
    w, x = weights, original
    y = np.where(seen[:, :, None], edited, 0.0)
    offset = y.mean(2)
    direct = np.where(seen, offset, np.inf).min(1)
    known = seen.all(0)
    beta = slope(x, y, w, shrink)
    residual = (measured - x)[:, None, :]
    correction = np.where(known[None, :, None], beta * residual, np.maximum(residual, 0))
    adjusted = np.maximum(0, y + correction).mean(2)
    projection = np.where(seen, adjusted, np.inf).min(1)

    # Unknown values cannot improve path stability or minimum similarity.
    # They can only increase range, largest change, and evidence of motion.
    largest = offset.max(1)
    spread = np.maximum(largest - direct, 0) / (largest + shrink)
    stable = np.all(~seen | unchanged.all(2), axis=1)
    match = 1 - abs(y - x[:, None, :]) / (y + x[:, None, :] + shrink)
    overlap = np.where(seen, match.mean(2), 1).min(1)
    distance = w @ np.where(seen, abs(offset - x.mean(1)[:, None]), 0).max(1)
    context = np.array(
        [
            [
                1.0,
                w @ stable,
                w @ spread,
                w @ overlap,
                distance / (distance + drift),
                w @ (y.max(1).sum(1) > shrink),
                w @ (x.sum(1) > shrink),
                measured.mean() > 0.001,
            ]
        ]
    )
    basis = np.zeros((1, 2 * len(w), RANKS))
    both = order_basis(np.stack((direct, projection)), w)
    basis[0, : len(w), :4], basis[0, len(w) :, 4:] = both
    rep = Encoding(direct[None, :], projection[None, :], w, context, basis)
    return _optimistic(rep, 0, matrix)


def partial_bound(margins, weights, floor, *, cantelli=False):
    """Bound a nonnegative standardized margin even when some atoms are infinite.

    If Y <= X and E[Y]>0, the squared distance of the vector of ones
    to the cone {y: y<=tX, t>=0} cannot exceed 1/(1+z^2). Its projection
    residual is (1-tX)+ on finite atoms and zero elsewhere. Optimize t by
    removing large positive atoms from the quadratic one at a time.
    Check the result with the dual inequality, so a suboptimal t, ties,
    or floating-point root error can only make a rejection less likely.
    """
    x, w = np.asarray(margins, float), np.asarray(weights, float)
    if (
        x.shape != w.shape
        or x.ndim != 1
        or np.isnan(x).any()
        or np.isneginf(x).any()
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-9
        or not np.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError("Expected normalized weights, finite or unbounded margins and a positive floor")
    w = w / w.sum()
    if cantelli:
        fail = w[x <= 0].sum()
        return float(np.sqrt(max(0.0, 1 - fail) / fail)) if fail > 0 else np.inf
    finite = np.isfinite(x) & (w > 0)
    if not finite.any():
        return np.inf
    if np.all(finite | (w == 0)):
        return score_bound(x[finite], w[finite], floor, dual=True)
    # X is sorted in the planner, but keep this primitive permutation invariant.
    xx, ww = x[finite], w[finite]
    order = xx.argsort()
    first = np.cumsum((xx * ww)[order])
    second = np.cumsum((xx**2 * ww)[order])
    last = len(xx) - 1
    while last > 0 and first[last] > 0 and xx[order[last]] * first[last] > second[last]:
        last -= 1
    t = max(0.0, first[last] / second[last]) if second[last] > 0 else 0.0
    density = np.zeros_like(w)
    density[finite] = np.maximum(0, 1 - t * xx)
    norm = w @ density
    if norm <= 1e-14:
        density[finite] = 1
        norm = w @ density
    density /= norm
    radius = np.sqrt(w @ (density - 1) ** 2)
    # Do not multiply zero by an unknown outcome.
    expectation = (ww * density[finite]) @ xx
    return float(radius + max(0.0, expectation) / floor)


@dataclass(frozen=True)
class SparseSearch:
    choice: int | None
    score: float | None
    queried: tuple[tuple[int, int], ...]  # (offset, world)
    finished: tuple[int, ...]
    law: Marginals | None
    center_bound: tuple[float, ...]
    trace: tuple[tuple[int, int, float, float], ...]


def search(
    commands,
    query: Callable[[int, int], tuple[np.ndarray, np.ndarray]],
    weights,
    original,
    measured,
    coefficient,
    *,
    goal,
    floor,
    threshold,
    shrink_m=0.008,
    drift_m=0.08,
    cantelli=False,
    record_trace=False,
):
    """Exactly match full decisions while issuing one world request at a time.

    Check highest-mass worlds first, center before corners. A completed
    offset uses the ordinary finite-support bound. Completing a command
    always scores its exact, unmodified distribution.
    """
    matrix = checked_matrix(coefficient)
    x, w, obs = (np.asarray(b, float) for b in (original, weights, measured))
    spans = np.asarray([c["span"] for c in commands])
    if (
        not commands
        or spans.shape != (len(commands), 2)
        or spans.dtype.kind not in "iu"
        or spans[0, 0]
        or (spans[:, 0] >= spans[:, 1]).any()
        or not np.array_equal(spans[1:, 0], spans[:-1, 1])
        or not np.isfinite([goal, floor, threshold, shrink_m, drift_m]).all()
        or threshold < 0
        or min(floor, shrink_m, drift_m) <= 0
        or w.ndim != 1
        or obs.ndim != 1
        or obs.size == 0
        or x.shape != (len(w), len(obs))
        or abs(w.sum() - 1) > 1e-10
        or any(not np.isfinite(v).all() or (v < 0).any() for v in (w, x, obs))
    ):
        raise ValueError("Invalid menu, observations, weights, or cutoffs")
    w = w / w.sum()
    seen = np.zeros((len(w), spans[-1, 1]), bool)
    peaks = np.zeros((*seen.shape, len(obs)))
    same = np.zeros_like(peaks, dtype=bool)
    order = np.argsort(-w, kind="stable").tolist()
    best, winner, law = threshold, None, None
    requested, finished, trace = [], [], []

    def excluded(value):
        return value < best - 1e-9 * (1 + abs(best))

    def cost(i):
        return commands[i]["cost"], commands[i]["label"], i

    def column(i, offset):
        a, b = spans[i]
        block = slice(a, b)
        for k in order:
            y, equal = query(offset, k)
            if (
                np.shape(y) != obs.shape
                or np.shape(equal) != obs.shape
                or np.asarray(equal).dtype != bool
                or not np.isfinite(y).all()
                or (np.asarray(y) < 0).any()
            ):
                raise ValueError("One valid peak and equality indicator per receiver required")
            peaks[k, offset], same[k, offset], seen[k, offset] = y, equal, True
            requested.append((offset, k))
            if k == order[-1]:
                break
            optimistic, mass = partial_envelope(
                w, x, obs, peaks[:, block], same[:, block], seen[:, block], matrix, shrink_m, drift_m
            )
            bound = partial_bound(optimistic - goal, mass, floor, cantelli=cantelli)
            if record_trace:
                trace.append((offset, k, bound, best))
            if excluded(bound):
                return bound, None
        if offset + 1 == b:
            complete = encode(commands, weights, x, peaks, obs, same, shrink_m=shrink_m, drift_m=drift_m)
            return np.inf, complete
        # The exact projection is now available. Ignore as-yet-unread offsets.
        partial = encode(
            [{"span": (0, offset + 1 - a)}],
            w,
            x,
            peaks[:, a : offset + 1],
            obs,
            same[:, a : offset + 1],
            shrink_m=shrink_m,
            drift_m=drift_m,
        )
        upper, mass = _optimistic(partial, 0, matrix)
        bound = score_bound(upper - goal, mass, floor)
        if record_trace:
            trace.append((offset, order[-1], bound, best))
        return bound, None

    # A single-offset menu entry has already been evaluated after the center.
    centers = [column(i, int(a)) for i, (a, _) in enumerate(spans)]
    for i in sorted(range(len(commands)), key=lambda i: (-centers[i][0], cost(i))):
        bound, rep = centers[i]
        if excluded(bound):
            break
        a, b = spans[i]
        for j in range(a + 1, b):
            bound, rep = column(i, j)
            if excluded(bound):
                break
        if rep is not None:
            finished.append(i)
            exact = rep.predict(matrix)
            mu, sd = exact.moments(floor)
            z = float((mu[i] - goal) / sd[i])
            if z > best or (z == best and (winner is None or cost(i) < cost(winner))):
                winner, best = i, z
                law = Marginals(exact.x[i : i + 1], exact.p[i : i + 1])
    return SparseSearch(
        winner,
        None if winner is None else best,
        tuple(requested),
        tuple(finished),
        law,
        tuple(b for b, _ in centers),
        tuple(trace),
    )
