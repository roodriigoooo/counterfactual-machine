"""Order statistics, affine compression and exact conditional response scores."""

import itertools

import numpy as np
import pytest

from counterfactual.paired_response import decode
from counterfactual.response_ranks import (
    DIM,
    FIXED,
    RANKS,
    encode,
    fit,
    gate_matrix,
    order_basis,
)


def example():
    rng = np.random.default_rng(67)
    w = np.array([0.25, 0.1, 0.05, 0.3, 0.17, 0, 0.08, 0.05])
    x = np.round(rng.random((8, 4)), 1)
    y = np.round(rng.random((8, 13, 4)), 1)
    x[1:4] = 0
    y[:, :5] = x[:, None]
    xy = y == x[:, None]
    actions = [{"span": [0, 5]}, {"span": [5, 12]}, {"span": [12, 13]}]
    return actions, w, x, y, x[0], xy


def test_exact_order_statistics_including_zeros_and_ties():
    x = np.array([[2, 1, 0, 2], [4, 3, 1, 0], [3, 3, 3, 3]])
    w = np.array([0.27, 0, 0.3, 0.43])
    mass = order_basis(x, w)
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-14)
    np.testing.assert_allclose(mass.mean(2), np.broadcast_to(w, x.shape), atol=1e-14)
    for j, row in enumerate(x):
        for value in np.unique(row):
            expected = sum(
                np.prod(w[list(draw)]) * (np.sort(row[list(draw)]) == value)
                for draw in itertools.product(range(len(w)), repeat=4)
            )
            np.testing.assert_allclose(mass[j, row == value].sum(0), expected, atol=1e-14)


def test_fixed_controls_match_original_formulas_and_survival_identities():
    c, *data = example()
    encoding = encode(c, *data)
    rules = encoding.controls()
    assert tuple(rules) == FIXED
    reference, _ = decode(*data, 0.008)
    target = np.array([0.2, 0, 0.45])
    for name in ("direct", "projection"):
        np.testing.assert_allclose(rules[name].crps(target), reference[name].worst(c).crps(target))
    for law in rules.values():
        np.testing.assert_allclose(law.p.sum(1), 1)
        assert np.min(law.p) >= 0
    for t in np.arange(0, 1, 0.05):
        a, b = rules["direct"].survival(t), rules["projection"].survival(t)
        for name, expected in {
            "direct_min": a**2,
            "projection_min": b**2,
            "pool_minima": (a**2 + b**2) / 2,
            "pooled_min": ((a + b) / 2) ** 2,
            "independent_min": a * b,
        }.items():
            np.testing.assert_allclose(rules[name].survival(t), expected, atol=1e-14)


@pytest.mark.parametrize("conditional", [True, False])
def test_exact_crps_gram_fit_and_convexity_over_all_context_vertices(conditional):
    rep = encode(*example())
    target = np.array([0.4, 0.43, 0.56])
    gram = rep.gram(target)
    solution = fit(gram, 0.015, contextual=conditional)
    assert solution["regularized_gap_mm"] < 1e-8
    matrix = np.array(solution["coefficient"])
    direct = rep.predict(matrix)
    exact = []
    for y, x, p in zip(target, direct.x, direct.p, strict=True):
        exact.append(p @ abs(x - y) - 0.5 * p @ abs(x[:, None] - x) @ p)
    np.testing.assert_allclose(1000 * np.mean(exact), solution["fit_mm"], atol=1e-10)
    np.testing.assert_allclose(exact, direct.crps(target), atol=1e-12)
    vertices = np.array([[1, *u] for u in itertools.product((0, 1), repeat=DIM - 1)])
    ranks = vertices @ matrix
    assert ranks.min() >= -1e-12
    np.testing.assert_allclose(ranks.sum(1), 1)
    np.testing.assert_allclose(ranks, vertices @ gate_matrix(conditional).T @ solution["simplex"], atol=1e-12)
    uniform = np.zeros((DIM, RANKS))
    uniform[0] = 1 / RANKS
    np.testing.assert_allclose(rep.predict(uniform).crps(target), rep.controls()["pool"].crps(target))
    assert solution["fit_mm"] <= uniform.ravel() @ gram @ uniform.ravel() + 1e-10


def test_unchanged_command_and_invariance_to_world_and_receiver_order():
    c, w, x, y, z, u = example()
    a = encode(c, w, x, y, z, u)
    b = encode(c, w[::-1], x[::-1, ::-1], y[::-1, :, ::-1], z[::-1], u[::-1, :, ::-1])
    target = np.array([0.4, 0, 0.53])
    np.testing.assert_allclose(a.gram(target), b.gram(target), atol=1e-10)
    np.testing.assert_allclose(a.context, b.context, atol=1e-14)
    np.testing.assert_allclose(a.context[0, :5], [1, 1, 0, 1, 0])
    np.testing.assert_allclose(a.projection[0], z.mean())
    with pytest.raises(ValueError):
        encode(c[1:], w, x, y, z, u)
    with pytest.raises(ValueError):
        a.predict(np.zeros((DIM, RANKS)))
    with pytest.raises(ValueError):
        fit(a.gram(target), 0)
    with pytest.raises(ValueError):
        a.gram(target[:1])


def test_degenerate_response_requires_no_special_case():
    rep = encode([{"span": [0, 1]}], [1], [[0]], [[[0]]], [0], [[[True]]])
    gram = rep.gram([0])
    model = fit(gram, 0.01)
    np.testing.assert_allclose(model["simplex"], np.full((14, 8), 0.125))
    assert rep.predict(model["coefficient"]).crps(np.array([0.18]))[0] == pytest.approx(0.18)
