"""Learn a command's worst-excursion distribution without extra physics.

Each command has two predictions on the same weighted worlds. Four order
statistics of each law supply eight distributions. Their convex weights
depend on a bounded, permutation-invariant description of the response.
The exact integrated CDF score is quadratic in those weights, including
when several worlds place an atom at zero.
"""

from dataclasses import dataclass

import numpy as np

from .paired_response import slope

FEATURES = (
    "unchanged",
    "offset_range",
    "overlap",
    "drift",
    "edited_motion",
    "original_motion",
    "measured_motion",
)
DIM = len(FEATURES) + 1
RANKS = 8
FIXED = (
    "direct",
    "projection",
    "pool",
    "direct_min",
    "projection_min",
    "pool_minima",
    "independent_min",
    "coupled_min",
    "pooled_min",
)


@dataclass(frozen=True)
class Marginals:
    """Each row is one discrete command distribution, in meters."""

    x: np.ndarray
    p: np.ndarray

    def moments(self, floor):
        mean = (self.x * self.p).sum(1)
        variance = ((self.x - mean[:, None]) ** 2 * self.p).sum(1)
        return mean, np.maximum(floor, np.sqrt(variance))

    def crps(self, target):
        idx = self.x.argsort(axis=1)
        x = np.take_along_axis(self.x, idx, axis=1)
        f = np.take_along_axis(self.p, idx, axis=1).cumsum(1)[:, :-1]
        return (self.p * abs(self.x - target[:, None])).sum(1) - (f * (1 - f) * np.diff(x, axis=1)).sum(1)

    def survival(self, threshold):
        return (self.p * (self.x >= threshold)).sum(1)

    def iid_min(self):
        """Two independent draws, with survival function squared."""
        order = self.x.argsort(axis=1)
        x = np.take_along_axis(self.x, order, axis=1)
        p = np.take_along_axis(self.p, order, axis=1)
        # Each atom wins against itself and against either ordering with a larger atom.
        return Marginals(x, p * (p + 2 * np.maximum(0, 1 - p.cumsum(1))))


def order_basis(x, weights):
    """P(order statistic j of four draws equals atom k), for each command.

    Arg sorting assigns ties to sub-atoms. Summation at identical positions
    telescopes to the same CDF regardless of tie order. The formulas below
    factor the CDF increments to avoid subtracting near-equal probabilities.
    """
    order = x.argsort(axis=1)
    p = weights[order]
    a = np.maximum(p.cumsum(1) - p, 0)
    b = np.maximum(p[:, ::-1].cumsum(1)[:, ::-1] - p, 0)

    # Multinomial counts below, equal to and above the selected atom.
    # For the j-th statistic, at most j-1 are below and at most 4-j above.
    def first(t):
        return p * (4 * t**3 + p * (6 * t**2 + p * (4 * t + p)))

    def second(low, high):
        return p * (p * (6 * high**2 + 4 * p * high + p**2) + 4 * low * (3 * high**2 + 3 * p * high + p**2))

    sorted_mass = np.stack((first(b), second(a, b), second(b, a), first(a)), axis=-1)
    return np.take_along_axis(sorted_mass, order.argsort(1)[:, :, None], axis=1)


@dataclass(frozen=True)
class Encoding:
    direct: np.ndarray  # command x world
    projection: np.ndarray
    weights: np.ndarray
    context: np.ndarray  # command x (intercept + seven channels)
    basis: np.ndarray  # command x support x eight rank laws

    @property
    def support(self):
        return np.concatenate((self.direct, self.projection), axis=1)

    def controls(self):
        w = np.broadcast_to(self.weights, self.direct.shape)
        direct, projection = Marginals(self.direct, w), Marginals(self.projection, w)
        x, y = direct.iid_min(), projection.iid_min()

        def pool(a, b):
            return Marginals(np.c_[a.x, b.x], np.c_[a.p, b.p] * 0.5)

        independent = np.minimum(self.direct[:, :, None], self.projection[:, None, :])
        joint = w[:, :, None] * w[:, None, :]
        mixture = pool(direct, projection)
        return {
            "direct": direct,
            "projection": projection,
            "pool": mixture,
            "direct_min": x,
            "projection_min": y,
            "pool_minima": pool(x, y),
            "independent_min": Marginals(independent.reshape(len(w), -1), joint.reshape(len(w), -1)),
            "coupled_min": Marginals(np.minimum(self.direct, self.projection), w),
            "pooled_min": mixture.iid_min(),
        }

    def predict(self, coefficient):
        """A single affine map and a weighted sum. No rollout or sorting here."""
        ranks = self.context @ np.asarray(coefficient)
        if (
            ranks.shape != (len(self.direct), RANKS)
            or not np.isfinite(ranks).all()
            or ranks.min() < -1e-10
            or np.max(abs(ranks.sum(1) - 1)) > 1e-9
        ):
            raise ValueError("The decoder must produce convex rank weights")
        mass = np.einsum("akr,ar->ak", self.basis, np.maximum(ranks, 0))
        return Marginals(self.support, mass / mass.sum(1, keepdims=True))

    def gram(self, target):
        """Mean CRPS over commands in millimeters for any affine rank decoder.

        The indicator functions for two atoms, each centered at the outcome,
        have inner product equal to the overlap of their signed intervals.
        Accumulate these integrals exactly, with no threshold discretization.
        """
        if np.shape(target) != (len(self.direct),) or not np.isfinite(target).all():
            raise ValueError("Need one finite label per command")
        err = self.support - np.asarray(target)[:, None]
        magnitude = np.abs(err)
        overlap = np.minimum(magnitude[:, :, None], magnitude[:, None, :])
        overlap[(err[:, :, None] < 0) != (err[:, None, :] < 0)] = 0
        q = (self.basis.transpose(0, 2, 1) @ overlap) @ self.basis
        block = np.einsum("ai,aj,akl->ikjl", self.context, self.context, q)
        return block.reshape(DIM * RANKS, -1) * (1000 / len(q))


def encode(commands, weights, original, edited, measured, unchanged, *, shrink_m=0.008, drift_m=0.08):
    """Summarize simulated paired outcomes and the filtered original measurement.

    The axes of edited and unchanged are (world, execution offset, receiver).
    Spans are the contiguous blocks in the simulation bank, center first.
    """
    w, x, y, obs = (np.asarray(a, float) for a in (weights, original, edited, measured))
    same = np.asarray(unchanged)
    spans = np.asarray([c["span"] for c in commands])
    if (
        w.ndim != 1
        or not w.size
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1, rtol=0, atol=1e-10)
        or obs.ndim != 1
        or not obs.size
        or x.shape != (len(w), len(obs))
        or y.ndim != 3
        or y.shape[::2] != x.shape
        or same.shape != y.shape
        or same.dtype != bool
        or not np.isfinite([drift_m, shrink_m]).all()
        or min(drift_m, shrink_m) <= 0
        or any(not np.isfinite(a).all() or (a < 0).any() for a in (x, y, obs))
        or not commands
        or spans.shape != (len(commands), 2)
        or spans.dtype.kind not in "iu"
        or spans[0, 0] != 0
        or spans[-1, 1] != y.shape[1]
        or (spans[:, 0] >= spans[:, 1]).any()
        or not np.array_equal(spans[1:, 0], spans[:-1, 1])
    ):
        raise ValueError("Need aligned nonnegative measurements, weights and consecutive command spans")
    w = w / w.sum()
    starts = spans[:, 0]

    def smallest(v):
        return np.minimum.reduceat(v, starts, axis=1)

    def largest(v):
        return np.maximum.reduceat(v, starts, axis=1)

    beta = slope(x, y, w, shrink_m)
    adjusted = np.maximum(0, y + beta * (obs - x)[:, None])
    m = y.mean(-1)
    direct = smallest(m).T
    projection = smallest(adjusted.mean(-1)).T
    maximum = largest(m)
    stable = smallest(same.all(-1))
    overlap = 1 - np.abs(y - x[:, None]) / (y + x[:, None] + shrink_m)
    drift = w @ largest(abs(m - x.mean(1)[:, None]))
    n = len(commands)
    context = np.column_stack(
        (
            np.ones(n),
            w @ stable,
            w @ ((maximum - direct.T) / (maximum + shrink_m)),
            w @ smallest(overlap.mean(-1)),
            drift / (drift + drift_m),
            w @ (largest(y).sum(-1) > shrink_m),
            np.full(n, w @ (x.sum(1) > shrink_m)),
            np.full(n, obs.mean() > 0.001),
        )
    )
    basis = np.zeros((n, 2 * len(w), RANKS))
    basis[:, : len(w), :4] = order_basis(direct, w)
    basis[:, len(w) :, 4:] = order_basis(projection, w)
    return Encoding(direct, projection, w, context, basis)


def gate_matrix(contextual):
    """Averaging bounded binary gates is affine in the seven input features."""
    unit = np.eye(DIM)
    if not contextual:
        return unit[:1]
    return np.array([v for h in unit[1:] for v in (h, unit[0] - h)]) / (DIM - 1)


def fit(gram, ridge_mm, *, contextual=True):
    """Solve a strictly convex quadratic on a product of probability simplices.

    Solve on the current face, step to blocking zeros, then release one
    violating coordinate. The final linear minimization gap certifies
    suboptimality for the regularized *training* objective only.
    """
    gram = np.asarray(gram, dtype=float)
    if (
        gram.shape != (DIM * RANKS,) * 2
        or not np.isfinite(gram).all()
        or not np.allclose(gram, gram.T)
        or not np.isfinite(ridge_mm)
        or ridge_mm <= 0
    ):
        raise ValueError("Need a symmetric finite score matrix and positive ridge")
    gate = gate_matrix(contextual)
    groups = len(gate)
    design = np.kron(gate.T, np.eye(RANKS))
    size = design.shape[1]
    q = design.T @ ((gram + gram.T) * 0.5) @ design + np.eye(size) * (ridge_mm / groups)
    np.linalg.cholesky(q)
    constraints = np.repeat(np.eye(groups), RANKS, axis=1)
    w = np.full(size, 1 / RANKS)
    active = np.ones(size, bool)
    for iteration in range(10 * size):
        a = constraints[:, active]
        face = q[np.ix_(active, active)]
        inv = np.linalg.solve(face, a.T)
        multipliers = np.linalg.solve(a @ inv, np.ones(groups))
        candidate = np.zeros(size)
        candidate[active] = inv @ multipliers
        negative = candidate < -1e-11
        if negative.any():
            step = (w[negative] / (w[negative] - candidate[negative])).min()
            w += step * (candidate - w)
            active &= w > 1e-13
            w[~active] = 0
            continue
        w = np.maximum(0, candidate)
        W = w.reshape(groups, RANKS)
        W /= W.sum(1, keepdims=True)
        grad = 2 * (q @ w)
        minima = grad.reshape(groups, RANKS).min(axis=1)
        gap = float(grad @ w - minima.sum())
        if gap < 1e-8:
            coefficient = (design @ w).reshape(DIM, RANKS)
            x = coefficient.ravel()
            return {
                "coefficient": coefficient.tolist(),
                "simplex": W.tolist(),
                "fit_mm": float(x @ gram @ x),
                "regularized_gap_mm": max(0.0, gap),
                "iterations": iteration + 1,
            }
        direction = grad - 2 * (constraints.T @ multipliers)
        if active.all():
            break
        active[np.argmin(np.where(active, np.inf, direction))] = True
    raise ArithmeticError("No certificate for the fitted rank distribution")
