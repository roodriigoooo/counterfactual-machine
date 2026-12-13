"""The zero-motion test and the measured summary share a noise and time convention."""

import numpy as np
import pytest

from counterfactual.receiver_sensor import filter_peaks, noise_radius
from counterfactual.sensor_study import _predictions


def test_tail_bound_is_simultaneous_and_uses_raw_endpoint():
    radius = noise_radius(5, 121, 0.004, 0.05)
    x = -0.5 * (radius / 0.004) ** 2
    assert 5 * (119 * np.exp(x / (3 / 8)) + np.exp(x)) == pytest.approx(0.05)
    assert 0.012 < radius < 0.0123
    assert noise_radius(5, 121, 0.002, 0.05) == pytest.approx(0.5 * radius)
    assert noise_radius(3, 121, 0.004, 0.05) < radius < noise_radius(5, 201, 0.004, 0.05)
    assert noise_radius(5, 121, 0.004, 0.01) > radius


def test_threshold_includes_boundary_and_rejects_invalid_inputs():
    radius = noise_radius(3, 121, 0.004, 0.05)
    v = np.array([radius, 0.002, 0.05])
    np.testing.assert_array_equal(filter_peaks(v, 121, 0.004, 0.05), [0, 0, 0.05])
    np.testing.assert_array_equal(v, [radius, 0.002, 0.05])
    for bad in ([], [-1], [np.nan], [[0.1, 0.2]]):
        with pytest.raises(ValueError):
            filter_peaks(bad, 121, 0.004, 0.05)
    for args in ((0, 121, 0.004, 0.05), (4, 1, 0.004, 0.05), (3, 10, 0, 0.05), (4, 21, 0.004, 1.1)):
        with pytest.raises(ValueError):
            noise_radius(*args)


def test_filter_only_changes_the_transferred_observation():
    data = {
        "weights": np.array([[0.25, 0.75]]),
        "measured": np.array([0.008, 0.16]),
        "original": np.array([[[0, 0.1], [0, 0.16]]]),
        "edited": np.array([[[[0, 0.1]], [[0, 0.16]]]]),
        "unchanged": np.ones((1, 2, 1, 2), bool),
    }
    cfg = {
        "observation_frames": 121,
        "inference": {"sigma": 0.004},
        "null_family_alpha": 0.05,
        "seeds": [0],
        "goal_m": 0.18,
        "shrink_m": 0.008,
        "spread_floor_m": 0.008,
    }
    runs, _ = _predictions([{"label": "only", "cost": 1, "span": [0, 1]}], data, cfg)
    estimates = runs["0"]["arms"]
    assert estimates["projection"]["mu_m"] == pytest.approx([0.08])
    assert estimates["unfiltered"]["mu_m"] == pytest.approx([0.084])
    assert estimates["direct"]["mu_m"] == pytest.approx([0.0725])
