"""Vary every unfinished world, projection slope, threshold and tie order."""

import numpy as np
import pytest

from counterfactual.response_ranks import encode, gate_matrix
from counterfactual.sparse_ranks import partial_bound, partial_envelope, search


def trial(rng):
    k, r, n = rng.integers(1, 10), rng.integers(1, 6), rng.integers(1, 9)
    ends = np.r_[0, rng.integers(1, 6, size=n).cumsum()]
    commands = [
        {"cost": int(rng.integers(3)), "span": [ends[i], ends[i + 1]], "label": str(i)} for i in range(n)
    ]
    x = np.round(rng.uniform(0, 0.6, (k, r)), 2)
    same = rng.random((k, ends[-1], r)) < rng.random()
    y = np.where(same, x[:, None], rng.random(size=same.shape) ** 2)
    w = rng.dirichlet(np.full(k, 0.2))
    h = gate_matrix(True)
    matrix = h.T @ rng.dirichlet(np.full(8, 0.07), size=len(h))
    return commands, w, x, y, rng.uniform(0, 0.4, r), same, matrix


def test_envelope_covers_world_specific_masks_with_unknown_projection_slope():
    rng = np.random.default_rng(2525)
    for _ in range(100):
        _, w, x, y, obs, same, m = trial(rng)
        cmd = [{"span": [0, y.shape[1]]}]
        true = encode(cmd, w, x, y, obs, same).predict(m)
        mask = rng.random(y.shape[:2]) < rng.uniform()
        # Unseen input slots must not be inspected by the partial predictor.
        hidden = np.where(mask[:, :, None], y, np.nan)
        upper, mass = partial_envelope(w, x, obs, hidden, same, mask, m, 0.008, 0.08)
        grid = np.unique(np.r_[true.x[0], upper])
        actual = (true.x <= grid[:, None] + 1e-13) @ true.p[0]
        assert np.all((upper <= grid[:, None]) @ mass <= actual + 1e-10)
        for goal in (0.001, 0.18):
            mu, sd = true.moments(0.008)
            if mu[0] >= goal:
                z = (mu[0] - goal) / sd[0]
                for method in (True, False):
                    assert z <= partial_bound(upper - goal, mass, 0.008, cantelli=method) + 1e-9


def test_cone_bound_includes_arbitrarily_large_completions():
    rng = np.random.default_rng(20261213)
    assert np.isinf(partial_bound([np.inf], [1.0], 0.008))
    assert partial_bound([-1, np.inf], [0.8, 0.2], 0.008) == pytest.approx(0.5)
    assert partial_bound([-1, 1, np.inf], [0.3, 0.3, 0.4], 0.008) < partial_bound(
        [-1, 1, np.inf], [0.3, 0.3, 0.4], 0.008, cantelli=True
    )
    for _ in range(400):
        w = rng.dirichlet(np.ones(7))
        x = rng.normal(0, 0.03, size=7)
        x[rng.random(7) < 0.5] = np.inf
        y = np.minimum(x, rng.uniform(0.001, 0.08, size=(50, 7)))
        y = np.vstack([y, np.minimum(x, rng.lognormal(0, 20, (20, 7)))])
        mu = y @ w
        sd = np.sqrt(((y - mu[:, None]) ** 2) @ w)
        z = mu / np.maximum(0.008, sd)
        if z.max() >= 0:
            assert z.max() <= partial_bound(x, w, 0.008) + 1e-10
    with pytest.raises(ValueError):
        partial_bound([np.inf, np.nan], [0.5, 0.5], 0.1)


def test_matches_every_full_choice_including_threshold_ties_and_singletons():
    rng = np.random.default_rng(10425)
    for i in range(125):
        commands, w, x, y, obs, same, m = trial(rng)
        full = encode(commands, w, x, y, obs, same).predict(m)
        goal = rng.uniform(0.001, 0.5)
        mu, sd = full.moments(0.008)
        z = (mu - goal) / sd
        k = min(range(len(z)), key=lambda j: (-z[j], commands[j]["cost"], commands[j]["label"]))
        threshold = max(z[k], 0.0) if i % 4 == 0 else rng.uniform(0, 3)
        for mode in (False, True):
            calls = []

            def query(j, s, calls=calls, y=y, same=same):
                calls.append((j, s))
                return y[s, j], same[s, j]

            decision = search(
                commands, query, w, x, obs, m, goal=goal, floor=0.008, threshold=threshold, cantelli=mode
            )
            assert tuple(calls) == decision.queried
            assert len(calls) == len(set(calls))
            if z[k] >= threshold:
                assert decision.choice == k
                assert decision.score == pytest.approx(z[k])
                np.testing.assert_array_equal(decision.law.p[0], full.p[k])
                a, b = commands[k]["span"]
                assert sum(a <= j < b for j, _ in calls) == len(w) * (b - a)
            else:
                assert decision.choice is decision.law is None


def test_never_calls_unknown_world_after_irrefutable_bound():
    coef = np.zeros((8, 8))
    coef[0, :4] = 0.25

    def query(j, k):
        assert (j, k) == (0, 1)
        return np.zeros(1), np.array([True])

    result = search(
        [{"span": [0, 5], "cost": 0, "label": "A"}],
        query,
        [0.05, 0.95],
        [[0], [0]],
        [0],
        coef,
        goal=0.18,
        floor=0.008,
        threshold=1,
        record_trace=True,
    )
    assert result.choice is None and len(result.queried) == 1
    assert result.trace[0][2] < 1
