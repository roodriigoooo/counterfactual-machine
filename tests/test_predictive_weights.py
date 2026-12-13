"""Energy score identity, KKT certificate and information boundaries."""

import numpy as np
import pytest

from counterfactual.launch_example import friction_cdf
from counterfactual.launch_inference import LaunchPosterior
from counterfactual.predictive_weights import (
    basis_names,
    decode_weights,
    energy_gram,
    fit_mixture,
    residuals_m2,
    simplex_minimum,
    weight_basis,
)
from counterfactual.world_engine import apply_world_params, simulate_adaptive
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR,
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from counterfactual.world_smc import tempered_world_log_likelihood


def test_quadratic_energy_score_equals_discrete_expectation_including_duplicates():
    rng = np.random.default_rng(313)
    ref = rng.normal(size=(3, 10, 4, 2))
    paths = rng.normal(size=(5, *ref.shape))
    paths[1] = paths[0]
    paths[-1] = ref
    gram = energy_gram(paths, ref)
    w = rng.dirichlet(np.ones(len(paths)))

    def distance(a, b):
        return 1000 * np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1)))

    first = sum(p * distance(a, ref) for p, a in zip(w, paths, strict=True))
    spread = sum(w[i] * w[j] * distance(a, b) for i, a in enumerate(paths) for j, b in enumerate(paths))
    assert w @ gram @ w == pytest.approx(first - 0.5 * spread)
    assert np.linalg.eigvalsh(gram).min() > -1e-8
    np.testing.assert_allclose(gram[-1], 0, atol=1e-12)


@pytest.mark.parametrize("count", [1, 6, 31])
def test_simplex_solver_certificate_with_duplicate_and_correlated_experts(count):
    rng = np.random.default_rng(count)
    for ridge in (1e-4, 1.0, 10.0):
        atoms = rng.normal(size=(count, 8))
        atoms[-1] = atoms[0]
        gram = atoms @ atoms.T
        alpha = simplex_minimum(gram, ridge)
        assert alpha.min() >= 0 and alpha.sum() == pytest.approx(1)
        gradient = gram @ alpha + ridge * alpha
        np.testing.assert_allclose(gradient[alpha > 1e-10], gradient.min(), atol=1e-8)
        assert alpha[-1] == pytest.approx(alpha[0], abs=1e-8)
    with pytest.raises(ValueError):
        simplex_minimum(gram, 0)


def test_experts_respect_particle_permutation_drop_order_receiver_order_and_censoring():
    rng = np.random.default_rng(42)
    measured = rng.normal(size=(2, 41, 5, 2)) * 0.01
    paths = rng.normal(size=(8, *measured.shape)) * 0.01
    scales = [0.01, 0.155]
    stops = (15, 20)
    basis = weight_basis(paths, measured, stops, scales)
    assert basis.shape == (8, len(basis_names(scales)))
    np.testing.assert_allclose(basis.sum(0), 1)
    order = [0, 2, 4, 1, 3]
    reflection = np.array([-1, 1])
    transformed = weight_basis(
        paths[::-1, ::-1, :, order, :] * reflection,
        measured[::-1, :, order, :] * reflection,
        stops[::-1],
        scales,
    )
    np.testing.assert_allclose(transformed[::-1], basis)
    corrupted = paths.copy()
    corrupted[:, 1, :20, 0] += 10000
    np.testing.assert_allclose(weight_basis(corrupted, measured, stops, scales), basis)
    with pytest.raises(ValueError):
        residuals_m2(paths, measured, [1])
    with pytest.raises(ValueError):
        decode_weights(paths, measured, stops, scales, np.ones(3))


def test_fixed_expert_is_exactly_the_launch_is_kernel():
    prior = {**DEFAULT_PRIOR, "striker_mass": None}
    world, menu = generate_cascade_world(400014, 2)
    params = [sample_world_params(np.random.default_rng(s), 2, prior) for s in range(4)]
    theta = np.array([p.to_vector(False) for p in params])
    obs = [(menu[0], observe_world_drop(world, params[0], menu[0], 42)["obs_xy"])]
    paths = np.stack([simulate_adaptive(apply_world_params(world, p))[0] for p in params])
    score = tempered_world_log_likelihood(world, obs, theta, 0.155, striker_prefix_stops=(27,))
    p = np.exp(score - score.max())
    names = basis_names([0.155])
    alpha = np.eye(len(names))[names.index("path/0.155")]
    actual = decode_weights(paths[:, None], obs[0][1][None], (27,), [0.155], alpha)
    np.testing.assert_allclose(actual, p / p.sum(), atol=1e-12)


def test_fit_controls_are_nested_and_only_select_on_validation():
    size = len(basis_names([0.04, 0.155]))
    gram = np.eye(size)
    val = np.diag([5, 2, 3] + [1] * (size - 3))
    fit = fit_mixture(gram, val, [0.04, 0.155], [0.01, 0.1])
    assert fit["scalar"]["val_mm"] == 2
    assert fit["fixed"]["val_mm"] == 3
    assert np.count_nonzero(fit["temperatures"]["coefficients"][3:]) == 0
    np.testing.assert_allclose(fit["stack"]["coefficients"], 1 / size)


def test_marginal_friction_cdf_inverts_both_truncated_tails():
    # Equal reflected normal halves and a flat component.
    grid = np.linspace(0, 1, 101)
    params = [[1, 0, 0.7, 1, 0.2, 0.8, 0, 1, 0, 1]]
    from math import erf, sqrt

    width = erf(2 / sqrt(2)) / 2
    for sign in [-1, 1]:
        lo = 0.1 if sign == 1 else 0.5
        params.append([1, 0, 0.7, 0, lo, lo + 0.4, 0.5, sign * 0.2, 0.5 - width, width])
    post = LaunchPosterior(np.array(params), np.array([0.2, 0.4, 0.4]), (20,), ("bumper",), False)
    cdf = friction_cdf(post, grid)
    assert np.all(np.diff(cdf) >= 0)
    np.testing.assert_allclose(cdf, 1 - np.array(cdf[::-1]), atol=1e-12)
    draws = np.sort(post.sample(np.random.default_rng(12), 100000)[:, 3])
    np.testing.assert_allclose(np.searchsorted(draws, grid) / len(draws), cdf, atol=0.005)
