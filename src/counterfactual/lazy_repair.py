"""Exact short-circuiting of the fixed, nonnegative-threshold joint repair rule.

Each query evaluates one actuator offset in the same finite set of worlds.
Upper bounds determine which offsets can be omitted, never which proposal wins.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Search:
    choice: int | None
    score: float | None
    queried: tuple[int, ...]


def score_bound(margins, weights, floor, *, dual=True):
    """Upper bound the best nonnegative standardized score after further minima.

    For any probability vector q, the final margin vector y <= margins obeys
    E_w[y] <= E_q[margins] + ||q/w-1||_w sd_w(y) by Cauchy-Schwarz.
    We try a small family of q vectors and keep the tightest certificate.
    No numerical optimizer or accurate optimum is required for validity.
    """
    mean = float(weights @ margins)
    if mean < -1e-12:
        return -np.inf
    bound = max(0.0, mean) / floor
    if not dual or bound == 0 or len(margins) == 1:
        return bound

    # Upper clipping minimizes variance at a fixed achievable mean. Candidate
    # caps come from the stationary point and the variance-floor crossing on
    # each face. Every candidate is checked through the dual inequality.
    order = np.argsort(margins)
    x, w = margins[order], weights[order]
    p = np.cumsum(w)[:-1]
    tail = np.cumsum(w[::-1])[::-1][1:]
    first = np.cumsum(w * x)[:-1]
    second = np.cumsum(w * x**2)[:-1]
    stationary = np.divide(second, first, where=first > 1e-14, out=np.zeros_like(first))
    left_var = np.maximum(0, second - first**2 / p)
    junction = first / p + np.sqrt(np.maximum(0, floor**2 - left_var) / (p * tail))
    caps = np.concatenate((x, stationary, junction))
    tilt = np.maximum(caps[:, None] - x[None, :], 0)
    normalizer = tilt @ w
    ok = normalizer > 1e-14
    ratios = tilt[ok] / normalizer[ok, None]
    radius = np.sqrt((ratios - 1) ** 2 @ w)
    upper = radius + np.maximum(0, ratios @ (w * x)) / floor
    return float(upper.min(initial=bound))


def _search(commands, threshold, read, upper, final):
    """Query centers first. Preserve the cost and label tie-break for all winners."""
    if threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Joint selection requires a finite nonnegative threshold")
    requests = []

    def query(i):
        requests.append(i)
        return read(i)

    def cost(i):
        return commands[i]["cost"], commands[i]["label"], i

    centers = [query(c["span"][0]) for c in commands]
    bounds = [upper(value) for value in centers]
    order = sorted(range(len(commands)), key=lambda i: (-bounds[i], cost(i)))
    best, winner = threshold, None

    def ruled_out(bound):
        # A small roundoff allowance makes near-ties pay for a full comparison.
        return bound < best - 1e-10 * (1 + abs(best))

    for i in order:
        if ruled_out(bounds[i]):
            break
        a, b = commands[i]["span"]
        cap = centers[i]
        for offset in range(a + 1, b):
            cap = np.minimum(cap, query(offset))
            if offset + 1 < b and ruled_out(upper(cap)):
                break
        else:
            score = float(final(i, cap))
            if score > best or (score == best and (winner is None or cost(i) < cost(winner))):
                best, winner = score, i
    return Search(winner, None if winner is None else best, tuple(requests))


def select_lazy(commands, query, weights, goal, floor, threshold=0.0, *, dual=True):
    """Select at most one candidate. query(index) returns one travel per world."""
    w = np.asarray(weights, float)
    if (
        w.ndim != 1
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1)
        or not np.isfinite(goal)
        or not np.isfinite(floor)
        or floor <= 0
    ):
        raise ValueError("Expected normalized weights, finite goal and positive spread floor")
    active = w > 0
    probs = w[active] / w.sum()

    def read(i):
        value = np.asarray(query(i), dtype=float)
        if value.shape != w.shape or not np.isfinite(value).all():
            raise ValueError("Each query must return one finite value per world")
        return value[active]

    def upper(cap):
        return score_bound(cap - goal, probs, floor, dual=dual)

    def final(_, cap):
        mean = probs @ cap
        return (mean - goal) / max(floor, np.sqrt(probs @ (cap - mean) ** 2))

    return _search(commands, threshold, read, upper, final)


def replay_means(commands, prediction, goal, floor, threshold=0.0):
    """Audit the weaker, scalar-only bound on frozen records.

    Only the point means queried so far may bound a partially decoded edit.
    The recorded joint score is read only after all its offsets are requested.
    """

    def exact(i, _):
        return (prediction["joint_mean"][i] - goal) / prediction["joint_sd"][i]

    return _search(
        commands, threshold, prediction["point_mean"].__getitem__, lambda cap: (cap - goal) / floor, exact
    )
