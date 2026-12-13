"""Learn a convex combination of discrepancies by scoring intervened trajectories.

Weights depend only on the measured releases and their simulated counterparts.
An edit never enters the fit of weights for a new scene. Every proposed edit
is decoded using one and the same probability vector over possible worlds.
"""

import numpy as np

FAMILIES = ("path", "striker", "receivers", "early", "increments", "excursion")


def basis_names(scales):
    return ["uniform", *(f"{family}/{s:g}" for family in FAMILIES for s in scales)]


def residuals_m2(paths, measured, prefix_stops):
    """Squared discrepancies per particle, invariant to reflection and receiver order.

    The inputs have axes (particle, drop, frame, disk, coordinate) and
    (drop, frame, disk, coordinate). Times use a 60 Hz sampling grid.
    """
    if (
        paths.ndim != 5
        or paths.shape[1:] != measured.shape
        or paths.shape[-1] != 2
        or paths.shape[3] < 2
        or paths.shape[2] < 7
        or min(paths.shape) < 1
        or len(prefix_stops) != paths.shape[1]
        or not np.isfinite(paths).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("Expected aligned, finite particle and observation tracks")
    residual = paths - measured
    for i, stop in enumerate(prefix_stops):
        if not 0 <= stop <= measured.shape[1]:
            raise ValueError("Invalid prefix")
        residual[:, i, :stop, 0] = 0
    err = np.square(residual).sum(-1)
    # Mask any increments that cross the end of the conditioned prefix as well.
    delta = residual[:, :, 6:] - residual[:, :, :-6]
    for i, stop in enumerate(prefix_stops):
        delta[:, i, :stop, 0] = 0

    def excursion(xy):
        return np.sqrt(np.square(xy[..., 1:, :] - paths[:, :, :1, 1:, :].mean(axis=0)).sum(-1).max(-2))

    peaks = excursion(paths) - excursion(measured)
    return np.column_stack(
        (
            err.sum(3).mean((1, 2)),
            err[:, :, :, 0].mean((1, 2)),
            err[:, :, :, 1:].sum(3).mean((1, 2)),
            err[:, :, :61].sum(3).mean((1, 2)),
            np.square(delta).sum((3, 4)).mean((1, 2)),
            np.square(peaks).sum(2).mean(1),
        )
    )


def weight_basis(paths, measured, prefix_stops, bandwidths):
    """Each column assigns one normalized nonnegative weight to every particle."""
    scales = np.asarray(bandwidths, dtype=float)
    if scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all() or min(scales) <= 0:
        raise ValueError("Expected finite positive bandwidths")
    err = residuals_m2(paths, measured, prefix_stops)
    score = -0.5 * err[:, :, None] / np.square(scales)
    mass = np.exp(score - score.max(axis=0)).reshape(len(err), -1)
    basis = np.column_stack((np.ones(len(err)), mass))
    return basis / basis.sum(axis=0)


def energy_gram(paths, reference):
    """Gram in mm for joint Euclidean energy loss over edits, bodies and frames.

    Returns G such that w.T G w is the exact score of the discrete predictive
    distribution. The diagonal includes all mass, including ties and duplicates.
    The only quadratic array has size particles by particles.
    """
    if paths.ndim != 5 or paths.shape[1:] != reference.shape or paths.shape[-1] != 2:
        raise ValueError("Expected paths (particles, edits, frames, disks, 2)")
    error = np.asarray(paths - reference, dtype=np.float64).reshape(len(paths), -1)
    cross = (error @ error.T) * (2e6 / error.shape[1])
    norm2 = np.diag(cross)
    distance = np.sqrt(np.maximum(norm2[:, None] + norm2[None, :] - 2 * cross, 0))
    np.fill_diagonal(distance, 0)
    d = np.sqrt(norm2)
    return 0.5 * (d[:, None] + d[None, :] - distance)


def simplex_minimum(gram, ridge):
    """Active-set minimization of a positive definite quadratic on the simplex.

    On a face, solve the equality-constrained quadratic exactly. If this would
    leave the face, move only as far as the first zero and drop that vertex.
    A global KKT test either adds a violated vertex or certifies optimality.
    """
    gram = np.asarray(gram, dtype=np.float64)
    if (
        gram.ndim != 2
        or not len(gram)
        or gram.shape[0] != gram.shape[1]
        or not np.allclose(gram, gram.T)
        or not np.isfinite(gram).all()
        or not np.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Expected a finite symmetric Gram matrix and positive ridge")
    q = 0.5 * (gram + gram.T) + ridge * np.eye(len(gram))
    np.linalg.cholesky(q)
    x = np.zeros(len(q))
    x[np.argmin(q.diagonal())] = 1
    active = x > 0
    for _ in range(10 * len(x) ** 2):
        coeff = np.linalg.solve(q[np.ix_(active, active)], np.ones(active.sum()))
        candidate = np.zeros_like(x)
        candidate[active] = coeff / coeff.sum()
        negative = candidate < -1e-12
        if negative.any():
            step = np.min(x[negative] / (x[negative] - candidate[negative]))
            x += step * (candidate - x)
            active &= x > 1e-13
            x[~active] = 0
            x /= x.sum()
            continue
        x = np.maximum(candidate, 0)
        x /= x.sum()
        approx = q @ x
        j = int(approx.argmin())
        if x @ approx - approx[j] < 1e-9:
            return x
        active[j] = True
    raise ArithmeticError("No simplex optimality certificate")


def fit_mixture(train, val, bandwidths, penalties):
    """Use validation only for bandwidth and ridge choices, retaining fixed controls."""
    size = len(basis_names(bandwidths))
    scalar = 1 + len(bandwidths)
    if train.shape != (size, size) or val.shape != train.shape:
        raise ValueError("Mismatched dictionary or Gram matrices")
    identity = np.eye(size)
    models = {}

    def record(name, x, ridge=None):
        models[name] = {
            "coefficients": x.tolist(),
            "ridge_mm": ridge,
            "fit_mm": float(x @ train @ x),
            "val_mm": float(x @ val @ x),
        }

    record("uniform", identity[0])
    record("fixed", identity[1 + list(bandwidths).index(0.155)])
    record("scalar", identity[val.diagonal()[:scalar].argmin()])
    for name, count in (("temperatures", scalar), ("stack", size)):
        for ridge in penalties:
            x = np.zeros(size)
            x[:count] = simplex_minimum(train[:count, :count], ridge)
            if name not in models or x @ val @ x < models[name]["val_mm"]:
                record(name, x, ridge)
    return models


def decode_weights(paths, measured, prefix_stops, bandwidths, coefficients):
    """Return the common predictive weights for future interventions."""
    basis = weight_basis(paths, measured, prefix_stops, bandwidths)
    alpha = np.asarray(coefficients, dtype=float)
    if alpha.shape != (basis.shape[1],) or not np.isclose(alpha.sum(), 1) or np.any(alpha < 0):
        raise ValueError("Expected one simplex coefficient for each basis element")
    return basis @ alpha
