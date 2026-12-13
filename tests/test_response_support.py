"""Oracle checks against direct integration and dense mixtures."""

import numpy as np
import pytest

from counterfactual.response_ranks import DIM, RANKS, Marginals, encode, gate_matrix
from counterfactual.response_support import best_lower, limits, support_loss


def test_out_of_range_and_between_atoms_have_different_irreducible_errors():
    x = np.array([[0, 0, 2], [1, 1, 1], [4, 3, 2], [0, 3, 1], [0, 1, 4]], float)
    y = np.array([-1, 3, 3, 1.5, 3])
    outside, inside = support_loss(x, y)
    np.testing.assert_allclose(outside, [1, 2, 0, 0, 0])
    np.testing.assert_allclose(inside, [0, 0, 0, 0.375, 2 / 3])
    p = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0.25, 0.75], [0, 1 / 3, 2 / 3]])
    np.testing.assert_allclose(Marginals(x, p).crps(y), outside + inside)
    with pytest.raises(ValueError):
        support_loss(x, y[:3])


def test_mixture_can_beat_every_rank_individually_due_to_floor():
    m = np.array([[0.22, 0.3]])
    v = np.array([[0.0, 0.0081]])
    floor = 0.03
    best = best_lower(m, v, 2.0, floor)
    assert best[0] > np.max(m - 2 * np.maximum(floor, np.sqrt(v))) + 0.004
    u = np.linspace(0, 1, 100001)
    mu = 0.22 + 0.08 * u
    var = 0.0081 * u + 0.08**2 * u * (1 - u)
    grid = np.max(mu - 2 * np.maximum(floor, np.sqrt(var)))
    np.testing.assert_allclose(best, grid, atol=1e-6)


def test_any_mixture_is_bounded_and_pair_search_is_tight():
    rng = np.random.default_rng(61)
    m = rng.uniform(0, 0.4, (30, 5))
    v = rng.uniform(0, 0.12, (30, 5)) ** 2
    weights = rng.dirichlet(np.ones(5), size=400)
    for q in (0, 0.7, 2.3):
        bound = best_lower(m, v, q, 0.06)
        means = m @ weights.T
        sd = np.sqrt((v + m**2) @ weights.T - means**2)
        assert np.all(means - q * np.maximum(0.06, sd) <= bound[:, None] + 1e-12)
        grid = np.linspace(0, 1, 15001)
        test = np.zeros(len(m)) - np.inf
        for i in range(5):
            for j in range(i, 5):
                delta = (m[:, j] - m[:, i])[:, None]
                mu = m[:, i, None] + delta * grid
                var = (1 - grid) * v[:, i, None] + grid * v[:, j, None] + delta**2 * grid * (1 - grid)
                test = np.maximum(test, (mu - q * np.maximum(0.06, np.sqrt(var))).max(1))
        np.testing.assert_allclose(test, bound, atol=3e-5)


def test_forecast_decomposition_conserves_score_and_bounds():
    rng = np.random.default_rng(80)
    for identical in (True, False):
        x = rng.uniform(0, 0.4, (7, 3))
        y = np.repeat(x[:, None, :], 10, axis=1) if identical else rng.uniform(0, 0.4, (7, 10, 3))
        rep = encode(
            [{"span": [0, 5]}, {"span": [5, 10]}], rng.dirichlet(np.ones(7)), x, y, x[0], y == x[:, None]
        )
        coef = gate_matrix(True).T @ rng.dirichlet(np.ones(RANKS), size=2 * (DIM - 1))
        truth = np.array([0.01, 0.3])
        result = limits(rep, truth, coef, 1.6, 0.008)
        parts = np.array(result["components_mm"])
        assert parts.min() > -1e-5
        assert result["max_gap_mm"] < 1e-5
        np.testing.assert_allclose(parts.sum(1), rep.predict(coef).crps(truth) * 1000)
        assert np.all(np.array(result["rank_lower_m"]) >= np.array(result["forecast_lower_m"]) - 1e-10)
