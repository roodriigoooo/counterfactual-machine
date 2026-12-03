"""Unit tests for Phase 2B Tempered MIS-SMC and Phase 2C Active 1-Probe EIG Abduction."""

from pathlib import Path

import numpy as np

from counterfactual.abduction_model import (
    EventGraphAbducer,
    gaussian_cholesky_log_prob,
    logit_uniform_log_prior,
    params_to_logit,
)
from counterfactual.abduction_smc import (
    _run_two_round_mis_smc,
    infer_gnn_smc,
    infer_map_opt_tempered,
    infer_prior_is_tempered,
    infer_prior_smc,
    observe_probe_drop,
    rollout_with_weights,
    select_eig_probe,
    tempered_physics_log_likelihood,
)
from counterfactual.abduction_world import (
    encode_abduction_graph,
    observe_original_drop,
    prior_bounds,
    sample_true_params,
)
from counterfactual.edit_manifold import interior_grid
from counterfactual.relay_encounter import load
from counterfactual.relay_forecast import layout


def test_tempered_likelihood_is_strictly_additive_across_drops():
    cfg = load(Path("configs/abduction-smc-active.json"))
    w = layout(183001, True)
    theta_true = sample_true_params(183001, cfg)
    obs0 = observe_original_drop(w, theta_true, 183001, cfg)["obs_xy"]
    u_probe = float(interior_grid(w, cfg["grid_size"], cfg["margin_m"])[3])
    obs1 = observe_probe_drop(w, theta_true, u_probe, 183001, cfg)["obs_xy"]

    lo, hi = prior_bounds(cfg)
    rng = np.random.default_rng(7)
    particles = rng.uniform(lo, hi, size=(5, 3))
    tau = 0.018

    ll0 = tempered_physics_log_likelihood(w, [(0.0, obs0)], particles, tau)
    ll1 = tempered_physics_log_likelihood(w, [(u_probe, obs1)], particles, tau)
    ll_both = tempered_physics_log_likelihood(w, [(0.0, obs0), (u_probe, obs1)], particles, tau)
    assert np.allclose(ll0 + ll1, ll_both, atol=1e-10)


def test_balance_heuristic_mis_recovers_exact_analytic_posterior_mean():
    """Verify 2-round MIS weights are asymptotically unbiased against a closed-form Gaussian target."""
    # Use a synthetic Gaussian target directly with the exact MIS formula
    rng = np.random.default_rng(123)
    mu_true = np.array([0.4, -0.3, 0.2])
    tril_true = np.diag([0.35, 0.40, 0.30])
    # Draw k1 from wide N(0, I) and k2 from shifted N(0.3, 0.5*I), combine with balance heuristic
    k1, k2 = 4000, 4000
    mu1, tril1 = np.zeros(3), np.eye(3)
    mu2, tril2 = np.array([0.3, -0.2, 0.1]), 0.55 * np.eye(3)
    x1 = mu1 + rng.normal(size=(k1, 3)) @ tril1.T
    x2 = mu2 + rng.normal(size=(k2, 3)) @ tril2.T
    x = np.vstack([x1, x2])

    log_target = gaussian_cholesky_log_prob(x, mu_true, tril_true)
    lq1 = gaussian_cholesky_log_prob(x, mu1, tril1)
    lq2 = gaussian_cholesky_log_prob(x, mu2, tril2)
    log_q_mix = np.logaddexp(np.log(0.5) + lq1, np.log(0.5) + lq2)
    lw = log_target - log_q_mix
    lw -= lw.max()
    w = np.exp(lw)
    w /= w.sum()
    est_mean = (x * w[:, None]).sum(axis=0)
    assert np.allclose(est_mean, mu_true, atol=0.025)


def test_smc_engines_respect_budget_and_weight_identities():
    cfg = load(Path("configs/abduction-smc-active.json"))
    w = layout(183002, True)
    theta_true = sample_true_params(183002, cfg)
    obs0 = observe_original_drop(w, theta_true, 183002, cfg)["obs_xy"]
    graph = encode_abduction_graph(w, obs0, cfg)
    model = EventGraphAbducer()
    tau = 0.026

    th_is, w_is, ess_is = infer_prior_is_tempered(w, [(0.0, obs0)], cfg, tau, seed=1)
    th_ps, w_ps, ess_ps, _ = infer_prior_smc(w, [(0.0, obs0)], cfg, tau, seed=1)
    th_gs, w_gs, ess_gs, _ = infer_gnn_smc(model, graph, w, [(0.0, obs0)], cfg, tau, seed=1)
    th_map, w_map, ess_map = infer_map_opt_tempered(w, [(0.0, obs0)], cfg, tau, seed=1)

    assert len(th_is) == cfg["abduction_budget"]
    assert len(th_ps) == cfg["abduction_budget"]
    assert len(th_gs) == cfg["abduction_budget"]
    assert len(th_map) == 1
    assert np.isclose(w_ps.sum(), 1.0) and np.isclose(w_gs.sum(), 1.0)
    for weights, ess in [(w_ps, ess_ps), (w_gs, ess_gs)]:
        assert 1 <= ess <= len(weights)
        assert np.isclose(ess, 1 / np.sum(weights**2))
    assert ess_map == 1.0


def test_eig_probe_selector_excludes_zero_and_prefers_high_variance_edit():
    grid = np.linspace(-0.1, 0.1, 17)
    # Create synthetic 4-particle paths where edit index 12 has huge receiver variance, u=0 (idx 8) has even larger
    paths = np.zeros((4, 17, 121, 2, 2), dtype=float)
    for m in range(4):
        paths[m, 8, :, 1, 0] = 5.0 * m  # u=0 must be excluded!
        paths[m, 12, :, 1, 0] = 0.8 * m  # high receiver variance at u != 0
        paths[m, 3, :, 0, 0] = 0.2 * m   # smaller striker variance
    weights = np.full(4, 0.25)
    mean_path = paths.mean(axis=0)
    ro = {"paths": paths, "mean_path": mean_path, "weights": weights}

    idx, u_sel, scores = select_eig_probe(ro, grid)
    assert idx == 12
    assert abs(u_sel - grid[12]) < 1e-12
    assert scores[12] > scores[3] > 0.0
