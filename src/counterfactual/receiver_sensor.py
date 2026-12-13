"""Simultaneous stationary-receiver envelope for the measured excursion summary."""

import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=64)
def noise_radius(receivers: int, frames: int, sigma: float, alpha: float) -> float:
    """Return a conservative familywise threshold in physical distance units.

    Under no motion, displacement from the known release has independent
    Gaussian components. The (1,2,1)/4 filter multiplies variance by 3/8.
    The final frame is raw. The union bound permits correlations across time.
    """
    if (
        not isinstance(receivers, int)
        or receivers < 1
        or not isinstance(frames, int)
        or frames < 3
        or not math.isfinite(sigma)
        or sigma <= 0
        or not 0 < alpha < 1
    ):
        raise ValueError("Need positive sensor noise, valid counts and a probability level")

    def bound(r):
        t = -0.5 * (r / sigma) ** 2
        return receivers * ((frames - 2) * math.exp(t / (3 / 8)) + math.exp(t))

    lo = 0.0
    hi = sigma * math.sqrt(2 * math.log(receivers * (frames - 1) / alpha))
    for _ in range(60):
        middle = (lo + hi) * 0.5
        if bound(middle) > alpha:
            lo = middle
        else:
            hi = middle
    return hi


def filter_peaks(values, frames, sigma, alpha):
    """Retain the measured magnitude when the stationary null is rejected."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected one finite, nonnegative peak per receiver")
    cutoff = noise_radius(len(x), frames, sigma, alpha)
    return np.where(x <= cutoff, 0.0, x)
