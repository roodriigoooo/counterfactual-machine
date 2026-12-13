"""Joint route mass, conditional refinement, and exchangeable parent accounting."""

import numpy as np

from counterfactual.launch_opportunity import identify, resolve
from counterfactual.route_study import _effects, sparse_bootstrap
from counterfactual.route_update import continue_launch, preserve_routes
from counterfactual.structural_repairs import make_layout
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR,
    observe_world_drop,
    sample_world_params,
)

PRIOR = dict(DEFAULT_PRIOR, striker_mass=None)


def _windows(pid, n):
    w, probes, _ = make_layout(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, PRIOR)
    return [
        identify(w, e, observe_world_drop(w, truth, e, pid + 1100000 + j)["obs_xy"], 0.004)
        for j, e in enumerate((probes[0], probes[1 + pid % (len(probes) - 1)]))
    ]


def test_preserved_masses_include_all_friction_intervals_and_ignore_empty_route():
    early = np.array([[0.35, 0.15, 0.05, 0], [0.1, 0.15, 0.2, 0]])
    labels = np.array([0, 0, 1, 2])
    scores = np.array([[0.0, 1.0, -999, 4000.0], [0.1, -0.1, -1000, 4000.0]])
    p, w, h = preserve_routes(early, scores, labels, 3)
    np.testing.assert_allclose(p, [0.75, 0.25, 0])
    np.testing.assert_allclose(np.bincount(labels, weights=w.sum(0)), p)
    np.testing.assert_allclose(h[:, 2:], 0)
    np.testing.assert_allclose(h.sum(), 1)
    # A route-specific normalizing constant cannot change any of the results.
    offset = np.array([1000, 1000, -850, 0])
    _, w2, h2 = preserve_routes(early, scores + offset, labels, 3)
    np.testing.assert_allclose(w, w2)
    np.testing.assert_allclose(h, h2)


def test_no_close_pass_is_exactly_the_explicit_bypass_control():
    o = _windows(590024, 2)
    assert not any(f.earlier for f in o)
    fitted = continue_launch(o, PRIOR, 0.004, seed=73101)
    base, _ = resolve(o, PRIOR, 0.004, mode="nullable", seed=73101)
    assert fitted.extra_points == 0
    assert fitted.continued is fitted.hard is fitted.short
    np.testing.assert_array_equal(fitted.short.points, base.points)
    np.testing.assert_array_equal(fitted.short.weights, base.weights)


def test_joint_route_not_reconstructed_from_independent_probabilities():
    # Both releases have the same near-bumper launch geometry. The later
    # ramp edit does not create mixed first routes (hit, miss) or (miss, hit).
    windows = _windows(590392, 5)
    fit = continue_launch(windows, PRIOR, 0.004, seed=73101)
    assert fit.indices == (0, 1)
    np.testing.assert_array_equal(fit.routes, [[False, False], [True, True]])
    short, _ = resolve(windows, PRIOR, 0.004, mode="first", seed=73101)
    np.testing.assert_allclose(fit.short.weights, short.weights, atol=1e-12)
    np.testing.assert_allclose(fit.short.points, short.points, atol=1e-11)
    assert fit.extra_points <= 2 * 1024


def test_reordering_releases_preserves_the_material_law():
    o = _windows(650046, 2)
    fit = continue_launch(o, PRIOR, 0.004, seed=73101)
    rev = continue_launch(o[::-1], PRIOR, 0.004, seed=73101)
    assert 0 < min(fit.probabilities) < 0.5
    assert fit.extra_points > 0
    for mode in ("short", "hard", "continued"):
        a, b = getattr(fit, mode), getattr(rev, mode)
        np.testing.assert_allclose(a.weights.sum(), 1)
        np.testing.assert_allclose(a.points, b.points, atol=1e-10)
        np.testing.assert_allclose(a.weights, b.weights, atol=1e-10)
    original = fit.short.weights @ fit.short.points[:, :3]
    updated = fit.continued.weights @ fit.continued.points[:, :3]
    assert np.linalg.norm(original - updated) > 0.01


def test_sparse_resampling_preserves_zeros_and_size_strata():
    rows = [
        {"n": n, "flags": [flag, False]}
        for n, flag in [(4, True), (5, False), (4, True), (6, True), (6, False), (5, False)]
    ]
    counts = sparse_bootstrap(rows, {"bootstrap_draws": 10000})
    assert counts.shape == (10000, 3)
    assert np.all(counts[:, :2].sum(1) == 2)
    np.testing.assert_allclose(counts.mean(0), 1, atol=0.04)
    result = _effects(np.ones(3), counts, len(rows), True)
    assert result["all"]["mean"] == 0.5 and result["exposed"]["mean"] == 1
    assert result["all"]["ci95"] == [2 / 6, 4 / 6]
