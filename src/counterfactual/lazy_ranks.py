"""Certified early stopping for an affine mixture of order statistics.

More execution checks can only lower each world's minimum. They also change
the mixing weights. Bound both changes by taking a lower CDF envelope over
the remaining feasible feature box, then apply the scalar dual inequality
to a quantile coupling with this optimistic distribution.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .lazy_repair import score_bound
from .response_ranks import DIM, RANKS, Encoding, Marginals, encode


def checked_matrix(coefficient):
    """Certify the entire feature cube, including any partially observed query."""
    m = np.asarray(coefficient, dtype=float)
    if (
        m.shape != (DIM, RANKS)
        or not np.isfinite(m).all()
        or not np.allclose(m.sum(1), np.eye(DIM)[0], rtol=0, atol=1e-11)
        or (m[0] + np.minimum(0, m[1:]).sum(0)).min() < -1e-11
    ):
        raise ValueError("Need affine rank weights valid over the whole feature cube")
    return m


def feature_box(c):
    """Enclose the final features of a command from any nonempty subset of its offsets."""
    # Path equality and minimum overlap can only fall. Range, maximum drift
    # and the fraction of worlds predicting motion can only grow.
    lo, hi = c.copy(), c.copy()
    lo[[1, 3]] = 0
    hi[[2, 4, 5]] = 1
    return lo, hi


def _optimistic(rep: Encoding, i, matrix):
    """The pointwise minimum of feasible CDFs is itself a CDF on this finite support."""
    x = rep.support[i]
    order = np.argsort(x)
    cdf = rep.basis[i, order].cumsum(0)
    lo, hi = feature_box(rep.context[i])
    slopes = cdf @ matrix.T
    lower = (slopes * np.where(slopes >= 0, lo, hi)).sum(1)
    # A downward round-off allowance moves any doubtful mass *up* the
    # ordered support. The final cumulative probability is exactly one.
    lower = np.maximum.accumulate(np.clip(lower - 1e-10, 0, 1))
    lower[-1] = 1
    mass = np.diff(lower, prepend=0)
    active = mass > 0
    return x[order][active], mass[active]


def optimistic(rep, i, coefficient):
    return _optimistic(rep, i, checked_matrix(coefficient))


def _upper(rep, i, matrix, goal, floor, dual):
    x, w = _optimistic(rep, i, matrix)
    return score_bound(x - goal, w, floor, dual=dual)


@dataclass(frozen=True)
class Search:
    choice: int | None
    score: float | None
    queried: tuple[int, ...]
    finished: tuple[int, ...]
    law: Marginals | None
    center_bound: tuple[float, ...]


def search(
    commands,
    query: Callable[[int], tuple[np.ndarray, np.ndarray]],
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
    dual=True,
):
    """Return the same accepted command as a full menu evaluation, or abstain.

    query(offset) returns world-by-receiver arrays of edited peak excursion
    and path equality with the original. It does not return reference labels.
    Missing corners are represented only by duplicates of their own center.
    Duplicates leave all extrema and monotone features unchanged.
    """
    matrix = checked_matrix(coefficient)
    if not commands or not np.isfinite([goal, floor, threshold]).all() or threshold < 0 or floor <= 0:
        raise ValueError("Require valid commands, a positive scale and nonnegative cutoff")
    spans = np.asarray([c["span"] for c in commands])
    if (
        spans.shape != (len(commands), 2)
        or spans.dtype.kind not in "iu"
        or spans[0, 0] != 0
        or np.any(spans[:, 0] >= spans[:, 1])
        or not np.array_equal(spans[1:, 0], spans[:-1, 1])
    ):
        raise ValueError("Commands must partition the offsets into nonempty consecutive spans")
    x = np.asarray(original)
    peaks = np.empty((len(x), spans[-1, 1], x.shape[1]))
    same = np.empty_like(peaks, dtype=bool)
    requested, finished = [], []

    def read(start, end):
        y, equal = query(int(start))
        if np.shape(y) != x.shape or np.shape(equal) != x.shape or np.asarray(equal).dtype != bool:
            raise ValueError("Query must supply matching peaks and Boolean path indicators")
        requested.append(int(start))
        peaks[:, start:end] = np.asarray(y)[:, None, :]
        same[:, start:end] = np.asarray(equal)[:, None, :]

    def summarize():
        return encode(commands, weights, original, peaks, measured, same, shrink_m=shrink_m, drift_m=drift_m)

    for a, b in spans:
        read(a, b)
    centers = summarize()
    bounds = tuple(_upper(centers, i, matrix, goal, floor, dual) for i in range(len(commands)))

    def cost(i):
        return commands[i]["cost"], commands[i]["label"], i

    winner, best, distribution = None, threshold, None

    def excluded(value):
        return value < best - 1e-9 * (1 + abs(best))

    for i in sorted(range(len(commands)), key=lambda i: (-bounds[i], cost(i))):
        if excluded(bounds[i]):
            break
        a, b = spans[i]
        current = centers
        for j in range(a + 1, b):
            read(j, j + 1)
            current = summarize()
            if j + 1 < b and excluded(_upper(current, i, matrix, goal, floor, dual)):
                break
        else:
            finished.append(i)
            full = current.predict(matrix)
            mu, sd = full.moments(floor)
            z = float((mu[i] - goal) / sd[i])
            if z > best or (z == best and (winner is None or cost(i) < cost(winner))):
                winner, best = i, z
                distribution = Marginals(full.x[i : i + 1], full.p[i : i + 1])
    return Search(
        winner, None if winner is None else best, tuple(requested), tuple(finished), distribution, bounds
    )
