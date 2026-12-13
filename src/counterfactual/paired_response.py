"""Predict receiver excursions by coupling the original and edited worlds.

Everything in this module is computed from the observation and predicted
trajectories. The clean reference is needed only for calibration and scoring.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Law:
    # An atom is a whole response surface, including all execution offsets.
    values: np.ndarray  # world x offset, in meters
    weights: np.ndarray

    def worst(self, commands):
        minima = np.stack([self.values[:, a:b].min(1) for a, b in (c["span"] for c in commands)], axis=1)
        return Law(minima, self.weights)

    def moments(self, floor):
        mean = self.weights @ self.values
        sd = np.sqrt(self.weights @ np.square(self.values - mean))
        return mean, np.maximum(floor, sd)

    def crps(self, target):
        """CRPS of each reported finite law via cumulative sorted masses."""
        order = self.values.argsort(axis=0)
        x = np.take_along_axis(self.values, order, axis=0)
        w = self.weights[order]
        cdf = np.cumsum(w, axis=0)[:-1]
        return self.weights @ abs(self.values - target) - (cdf * (1 - cdf) * np.diff(x, axis=0)).sum(0)


def peaks(xy):
    """One excursion per receiver. Input ends with (frame, disk, coordinate)."""
    track = xy[..., 1:, :]
    return np.linalg.norm(track - track[..., :1, :, :], axis=-1).max(axis=-2)


def observed_peaks(world, xy):
    """Use known release positions and smooth sensor noise before taking maxima."""
    origin = np.asarray([disk.position for disk in world.bodies[1:]])
    receivers = xy[:, 1:]
    avg = (receivers[:-2] + 2 * receivers[1:-1] + receivers[2:]) * 0.25
    points = np.concatenate((avg, receivers[-1:]))
    return np.linalg.norm(points - origin, axis=-1).max(axis=0)


def same_paths(original, edited, epsilon):
    """Per receiver equality across all observed frames in two simulated paths."""
    delta = edited[..., 1:, :] - original[..., 1:, :]
    return np.square(delta).sum(-1).max(-2) <= epsilon**2


def slope(original, edited, weights, shrink):
    """Minimize weighted Var(Y - b X) + shrink^2 (1 - b)^2 over b in [0, 1].

    The inputs end in receiver. One coefficient per offset and receiver.
    The same coefficient applies to all paired worlds at that offset.
    """
    if not np.isfinite(shrink) or shrink <= 0:
        raise ValueError("Need a positive shrinkage length")
    x = original - weights @ original
    var = weights @ np.square(x)
    # Centering the difference makes the identity exact even at zero variance.
    change = edited - original[:, None, :]
    cov = np.einsum("k,kr,kar->ar", weights, x, change)
    return np.clip(1 + cov / (var + shrink**2), 0.0, 1.0)


def decode(weights, original, edited, measured, unchanged, shrink):
    """Return five predictive laws without an additional simulator call.

    X[k,r] is predicted original travel and Y[k,a,r] its edited counterpart
    for world k, execution offset a and receiver r. All calibrations happen
    downstream of the minimum over execution offsets.
    """
    w, x, y, obs = [np.asarray(v, float) for v in (weights, original, edited, measured)]
    same = np.asarray(unchanged, bool)
    if (
        w.ndim != 1
        or not np.isclose(w.sum(), 1, rtol=0, atol=1e-10)
        or np.any(w < 0)
        or obs.ndim != 1
        or x.shape != (w.size, obs.size)
        or y.ndim != 3
        or y.shape[::2] != x.shape
        or same.shape != y.shape
        or min(y.shape) < 1
        or any(not np.isfinite(v).all() or np.any(v < 0) for v in (x, y, obs))
    ):
        raise ValueError("Expected nonnegative, aligned receiver excursions and normalized weights")
    w = w / w.sum()
    beta = slope(x, y, w, shrink)
    adjustment = (obs - x)[:, None, :]

    def paired(b):
        return Law(np.maximum(0.0, y + b * adjustment).mean(-1), w)

    # Integrate every independent pair exactly. One common original draw is
    # used at all offsets of the same edited world, including the corners.
    product = np.maximum(0.0, y[:, None] + adjustment[None]).mean(-1)
    return {
        "direct": Law(y.mean(-1), w),
        "paired": paired(1.0),
        "product": Law(product.reshape(-1, y.shape[1]), np.outer(w, w).ravel()),
        "unchanged": paired(same),
        "projection": paired(beta),
    }, beta
