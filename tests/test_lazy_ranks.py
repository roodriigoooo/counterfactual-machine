"""Adversarial and randomized checks of the changing-weight CDF certificate."""

from itertools import pairwise

import numpy as np
import pytest

from counterfactual.lazy_ranks import checked_matrix, feature_box, optimistic, search
from counterfactual.lazy_repair import score_bound
from counterfactual.response_ranks import DIM, RANKS, encode, gate_matrix


def _mixture(rng):
    gates = gate_matrix(True)
    return gates.T @ rng.dirichlet(np.full(RANKS, 0.15), size=len(gates))


def _trial(rng, n=5):
    marks = np.r_[0, rng.integers(1, 7, n).cumsum()]
    cmds = [
        {"cost": int(rng.integers(3)), "label": str(i), "span": (int(a), int(b))}
        for i, (a, b) in enumerate(pairwise(marks))
    ]
    k, d = rng.integers(1, 10), rng.integers(1, 5)
    x = np.round(rng.uniform(0, 0.4, (k, d)), 2)
    y = np.round(rng.uniform(0, 0.6, (k, marks[-1], d)), 2)
    same = rng.random(y.shape) < rng.random()
    y = np.where(same, x[:, None], y)
    measured = rng.uniform(0, 0.3, d)
    p = rng.dirichlet(np.full(k, 0.2))
    return cmds, p, x, y, measured, same


def test_all_prefix_cdf_envelopes_and_dual_bounds_hold_with_changing_ranks():
    rng = np.random.default_rng(8172)
    for _ in range(60):
        matrix = _mixture(rng)
        commands, w, x, y, z, same = _trial(rng, n=1)
        full = encode(commands, w, x, y, z, same)
        law = full.predict(matrix)
        goal, floor = rng.uniform(0, 0.4), 0.008
        mu, sd = law.moments(floor)
        for i in range(1, y.shape[1] + 1):
            rep = encode([{"span": (0, i)}], w, x, y[:, :i], z, same[:, :i])
            lo, hi = feature_box(rep.context[0])
            assert np.all(full.context[0] >= lo - 1e-12)
            assert np.all(full.context[0] <= hi + 1e-12)
            support, mass = optimistic(rep, 0, matrix)
            grid = np.unique(np.r_[support, law.x[0]])
            actual = np.sum(law.p * (law.x <= grid[:, None] + 1e-14), axis=1)
            optimistic_cdf = (support <= grid[:, None]) @ mass
            assert np.all(optimistic_cdf <= actual + 1e-10)
            if mu[0] >= goal:
                assert score_bound(support - goal, mass, floor) + 1e-9 >= (mu[0] - goal) / sd[0]


def test_search_matches_full_on_random_banks_and_never_reads_an_offset_twice():
    rng = np.random.default_rng(910)
    for i in range(110):
        commands, w, x, y, z, same = _trial(rng)
        matrix = _mixture(rng)
        full = encode(commands, w, x, y, z, same).predict(matrix)
        floor, goal = 0.008, rng.uniform(0.01, 0.55)
        mean, sd = full.moments(floor)
        scores = (mean - goal) / sd
        winner = min(
            range(len(commands)), key=lambda j: (-scores[j], commands[j]["cost"], commands[j]["label"])
        )
        threshold = max(0.0, scores[winner]) if i % 3 == 0 else rng.uniform(0, 3)
        calls = []

        def query(j, calls=calls, y=y, same=same):
            calls.append(j)
            return y[:, j], same[:, j]

        outcome = search(commands, query, w, x, z, matrix, goal=goal, floor=floor, threshold=threshold)
        assert len(calls) == len(set(calls))
        assert all(c["span"][0] in calls for c in commands)
        if scores[winner] >= threshold:
            assert outcome.choice == winner and winner in outcome.finished
            assert outcome.score == pytest.approx(scores[winner])
            np.testing.assert_allclose(outcome.law.p[0], full.p[winner])
        else:
            assert outcome.choice is outcome.law is outcome.score is None


def test_zero_margin_atom_at_cutoff_and_infeasible_vertex():
    cmds = [{"cost": a, "label": str(a), "span": (i * 3, i * 3 + 3)} for i, a in enumerate((2, 1))]
    coef = np.zeros((DIM, RANKS))
    coef[0] = 1 / RANKS
    args = (cmds, lambda j: (np.array([[0.25]]), np.array([[True]])), [1], [[0.25]], [0.25], coef)
    assert search(*args, goal=0.25, floor=0.01, threshold=0).choice == 1
    assert search(*args, goal=0.26, floor=0.01, threshold=0).queried == (0, 3)
    coef[1, :2] = [-0.5, 0.5]
    with pytest.raises(ValueError):
        checked_matrix(coef)
    with pytest.raises(ValueError):
        search(*args, goal=0.25, floor=0.01, threshold=-0.001)
