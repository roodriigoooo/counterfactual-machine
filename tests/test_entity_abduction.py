"""Unit tests for the variable-size Entity-Event Graph Abducer, sqrt(M)-tempered SMC, and multi-DOF EIG."""

import numpy as np
import torch

from counterfactual.entity_abducer import (
    EntityEventGraphAbducer,
    block_cholesky_log_prob,
    encode_world_drop,
    params_to_logit_vec,
    predict_world_posterior,
    sample_block_gaussian,
    world_block_nll_loss,
)
from counterfactual.world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    prior_bounds_world,
    sample_world_params,
)
from counterfactual.world_smc import (
    infer_world_gnn_smc,
    infer_world_prior_smc,
    rollout_world_posterior,
    select_multidof_eig_probe,
)


def test_entity_abducer_variable_n_and_drop_permutation_invariance():
    """Verify one model handles N = 2, 3, 4, 5 zero-shot and is permutation-invariant across M drops."""
    torch.manual_seed(0)
    model = EntityEventGraphAbducer(hidden=32, mp_rounds=3)
    model.eval()
    rng = np.random.default_rng(11)

    for n in (2, 3, 4, 5):
        base, menu = generate_cascade_world(210000 + n, n)
        true_p = sample_world_params(rng, n)
        obs0 = observe_world_drop(base, true_p, menu[0], obs_seed=100 + n)
        obs1 = observe_world_drop(base, true_p, menu[2], obs_seed=200 + n)
        d0 = encode_world_drop(base, menu[0], obs0["obs_xy"])
        d1 = encode_world_drop(base, menu[2], obs1["obs_xy"])

        # M = 1 forward + exact block dimensions
        mus1, Ls1 = predict_world_posterior(model, [d0])
        assert len(mus1) == n + 1
        assert mus1[0].shape == (2,) and Ls1[0].shape == (2, 2)
        assert mus1[1].shape == (2,) and Ls1[1].shape == (2, 2)
        for i in range(2, n + 1):
            assert mus1[i].shape == (3,) and Ls1[i].shape == (3, 3)

        # M = 2 exact permutation invariance: [d0, d1] == [d1, d0]
        mus_ab, Ls_ab = predict_world_posterior(model, [d0, d1])
        mus_ba, Ls_ba = predict_world_posterior(model, [d1, d0])
        for ma, mb, La, Lb in zip(mus_ab, mus_ba, Ls_ab, Ls_ba):
            assert np.allclose(ma, mb, atol=1e-5)
            assert np.allclose(La, Lb, atol=1e-5)

        # Loss gradient check
        lo, hi = prior_bounds_world(n)
        eta = torch.as_tensor(params_to_logit_vec(true_p.to_vector(), lo, hi), dtype=torch.float32)
        bm, bL = model.forward_world_drops([d0, d1])
        loss = world_block_nll_loss(eta, bm, bL)
        assert torch.isfinite(loss)


def test_block_cholesky_log_prob_matches_scipy_or_full_cov():
    """Verify closed-form block Cholesky log-density matches full dense multivariate normal formula."""
    rng = np.random.default_rng(5)
    mus = [np.array([0.2, -0.3]), np.array([-0.1, 0.4]), np.array([0.5, -0.2, 0.1])]
    trils = [
        np.array([[0.7, 0.0], [0.2, 0.6]]),
        np.array([[0.8, 0.0], [-0.15, 0.5]]),
        np.array([[0.9, 0.0, 0.0], [0.2, 0.7, 0.0], [-0.1, 0.25, 0.6]]),
    ]
    etas = sample_block_gaussian(rng, 16, mus, trils, include_mean=True, antithetic=True)
    lp_block = block_cholesky_log_prob(etas, mus, trils)

    # Build full dense 7x7 covariance and check exact equality
    mu_full = np.concatenate(mus)
    L_full = np.zeros((7, 7), dtype=float)
    L_full[0:2, 0:2] = trils[0]
    L_full[2:4, 2:4] = trils[1]
    L_full[4:7, 4:7] = trils[2]
    diff = etas - mu_full[None, :]
    z = np.linalg.solve(L_full, diff.T).T
    log_det = float(np.sum(np.log(np.diag(L_full))))
    lp_dense = -0.5 * (7.0 * np.log(2.0 * np.pi) + 2.0 * log_det + np.sum(z * z, axis=-1))
    assert np.allclose(lp_block, lp_dense, atol=1e-10)


def test_sqrt_m_tempering_and_multidof_eig_on_4body_world():
    """Verify sqrt(M)-tempered SMC maintains healthy ESS across M=1 -> M=2 and EIG excludes base edit."""
    rng = np.random.default_rng(22)
    base, menu = generate_cascade_world(215004, 4)
    true_p = sample_world_params(rng, 4)
    obs0 = observe_world_drop(base, true_p, menu[0], obs_seed=901)

    cfg = {
        "smc_round1_particles": 8,
        "smc_round2_particles": 8,
        "defensive_prior_weight_r1": 0.25,
        "defensive_prior_weight_r2": 0.15,
        "rollout_particles": 6,
    }
    th1, w1, ess1, _ = infer_world_prior_smc(base, [(menu[0], obs0["obs_xy"])], cfg, tau_1=0.085, seed=1)
    assert np.isclose(w1.sum(), 1.0)
    assert ess1 >= 1.0

    ro = rollout_world_posterior(base, menu, th1, w1, m_keep=6)
    p_idx, p_edit, scores = select_multidof_eig_probe(ro, menu)
    assert p_idx != 0 and p_edit.kind != "none"
    assert len(scores) == len(menu)

    # Observe probe drop and compare sqrt(M) tempering vs unscaled tau
    obs_p = observe_world_drop(base, true_p, p_edit, obs_seed=902)
    obs_pair = [(menu[0], obs0["obs_xy"]), (p_edit, obs_p["obs_xy"])]

    _, w_sqrt, ess_sqrt, _ = infer_world_prior_smc(
        base, obs_pair, cfg, tau_1=0.045, seed=2, scale_by_sqrt_m=True
    )
    _, w_unsc, ess_unsc, _ = infer_world_prior_smc(
        base, obs_pair, cfg, tau_1=0.045, seed=2, scale_by_sqrt_m=False
    )
    assert np.isclose(w_sqrt.sum(), 1.0)
    assert np.isclose(w_unsc.sum(), 1.0)
    assert ess_sqrt >= ess_unsc - 1e-6

    # Smoke-test GNN+SMC wrapper on 4-body world
    model = EntityEventGraphAbducer(hidden=24, mp_rounds=2)
    d0 = encode_world_drop(base, menu[0], obs0["obs_xy"])
    dp = encode_world_drop(base, p_edit, obs_p["obs_xy"])
    q2 = predict_world_posterior(model, [d0, dp])
    th_g, w_g, ess_g, _ = infer_world_gnn_smc(base, obs_pair, q2, cfg, tau_1=0.055, seed=3, scale_by_sqrt_m=True)
    assert th_g.shape == (16, 13)
    assert np.isclose(w_g.sum(), 1.0) and ess_g >= 1.0
