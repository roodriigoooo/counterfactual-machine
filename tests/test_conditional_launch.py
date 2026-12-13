"""Integration rules, support, repeated evidence and independent score checks."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from counterfactual.conditional_launch import (
    _conditional,
    _design,
    _drag,
    _incoming,
    conditional_launch,
)
from counterfactual.launch_inference import flight_window, infer_launch
from counterfactual.launch_integration_study import _inversion_error, crps
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR,
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)

PRIOR = {**DEFAULT_PRIOR, "striker_mass": None}


def _tracks():
    world, menu = generate_cascade_world(400021, 2)
    truth = sample_world_params(np.random.default_rng(3105), 2, PRIOR)
    drops = [observe_world_drop(world, truth, e, 1500 + i) for i, e in enumerate(menu[:2])]
    return world, truth, drops, [(d["edit"], d["obs_xy"]) for d in drops]


def test_crps_matches_brute_force_pairwise_distance():
    rng = np.random.default_rng(94)
    truth = rng.normal(size=4)
    x = rng.normal(size=(80, 4))
    np.testing.assert_allclose(
        crps(x, truth),
        abs(x - truth).mean(0) - 0.5 * abs(x[:, None] - x[None]).mean((0, 1)),
        atol=1e-13,
    )


def test_conditional_inverse_density_integrates_flat_interior_and_clipped_modes():
    u = (np.arange(16384) + 0.5) / 16384
    for precision, center in ((0, 0), (240, 0.7), (240, 0.99), (100, 0.32)):
        xx = np.full_like(u, precision)
        e, volume = _conditional(u, xx, center * xx, (0.45, 0.95))
        assert np.all((e >= 0.45) & (e <= 0.95))
        reference = 0.45 + 0.50 * u

        def density(x, center=center, precision=precision):
            return np.exp(-0.5 * precision * (x - center) ** 2)

        # A center outside the prior tests the importance correction after clipping.
        actual = np.mean(density(e) * np.exp(volume))
        assert actual == pytest.approx(0.5 * density(reference).mean(), rel=5e-6)


def test_preflight_proposal_corrects_to_original_prior():
    world, _, _, obs = _tracks()
    flights = [flight_window(world, *item, 0.004) for item in obs]
    points = (np.arange(16384) + 0.5) / 16384
    d, log_volume = _drag(points, flights, PRIOR, 1920, 0.004)
    assert np.all(np.diff(d) > 0) and np.all((d >= 0) & (d <= 0.5))
    xx, xy, yy = _incoming(flights, d[:3], 1920, 0.004)
    assert np.all(xx > 0)
    assert np.all(xx * yy >= xy**2)
    # Integrate a constant and a linear function. The defensive uniform mass
    # is tiny, so midpoint error can be larger outside the high-density cells.
    assert np.exp(log_volume).mean() == pytest.approx(0.5, abs=0.006)
    assert (d * np.exp(log_volume)).mean() == pytest.approx(0.125, abs=0.003)


def test_sobol_reproducibility_drop_exchange_and_no_label_access():
    world, truth, drops, obs = _tracks()
    with torch.random.fork_rng():
        a = conditional_launch(world, obs, PRIOR, count=1024)
        b = conditional_launch(world, obs[::-1], PRIOR, count=1024)
        original = infer_launch(world, obs, PRIOR)
    np.testing.assert_allclose(a.points, b.points, atol=1e-10)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-10)
    np.testing.assert_allclose(
        a.sample(np.random.default_rng(43), 4096).mean(0),
        original.sample(np.random.default_rng(43), 4096).mean(0),
        atol=0.02,
    )
    y = truth.to_vector(False)[[0, 1, 3, 4]]
    audit = _inversion_error(world, obs[0][0], drops[0], y, 0.004)
    assert audit["valid"] and audit["max_mm"] < 0.01
    with pytest.raises(ValueError):
        _design(96, 11)


def test_no_information_about_material_preserves_prior():
    base, truth, _, obs = _tracks()
    world = replace(base, segments=(), bumpers=(), horizon=0.18)
    track = observe_world_drop(world, truth, obs[0][0], 123)["obs_xy"]
    post = conditional_launch(world, [(obs[0][0], track)], PRIOR)
    assert post.impacts == (None,)
    values = post.sample(np.random.default_rng(153), 8192)
    np.testing.assert_allclose(values.mean(0)[2:], [0.7, 0.3], atol=0.01)
    np.testing.assert_allclose(values.std(0)[2:], np.full(2, 0.5 / np.sqrt(12)), atol=0.006)
