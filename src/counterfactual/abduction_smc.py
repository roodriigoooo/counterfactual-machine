"""Phase 2B (Tempered MIS-SMC) and Phase 2C (Active 1-Probe EIG) counterfactual abduction engines."""

import math

import numpy as np

from .abduction_model import (
    _normalize_log_weights,
    compress_particles,
    gaussian_cholesky_log_prob,
    logit_to_params,
    logit_uniform_log_prior,
    params_to_logit,
    predict_posterior,
    rollout_posterior_edits,
)
from .abduction_world import apply_world_params, prior_bounds, prior_midpoint
from .relay_adaptive import adaptive_forecast
from .relay_world import release


def tempered_physics_log_likelihood(base_world, observations, particles_theta, tau_m):
    """Tempered frame-averaged Gaussian log-likelihood over M >= 1 observed drops (u_m, obs_xy_m).

    For each observed drop m, log L_m(theta) = -0.5 * mean_sq_err(paths_m, obs_xy_m) / tau_m^2,
    where mean_sq_err averages squared Euclidean position error over all 121 frames x 2 bodies.
    All K particles x M drops execute in ONE batched adaptive_forecast call.
    """
    k = len(particles_theta)
    m = len(observations)
    edits_flat = np.tile(np.array([float(u) for u, _ in observations], dtype=float), k)
    masses_flat = np.repeat(particles_theta[:, 0], m)
    e_flat = np.repeat(particles_theta[:, 1], m)
    mu_flat = np.repeat(particles_theta[:, 2], m)

    paths, _, _, _ = adaptive_forecast(
        base_world,
        edits_flat,
        masses_flat,
        1920,
        restitution_scale=e_flat,
        friction_scale=mu_flat,
        record_events=False,
    )
    paths = paths.reshape(k, m, *paths.shape[1:])  # (K, M, 121, 2, 2)
    obs_stack = np.stack([obs for _, obs in observations], axis=0)  # (M, 121, 2, 2)
    # Sum over x,y (Euclidean squared distance per body-frame), average over frames & bodies
    sq_dist = ((paths - obs_stack[None, ...]) ** 2).sum(axis=-1)  # (K, M, 121, 2)
    mean_sq = sq_dist.mean(axis=(2, 3))  # (K, M)
    # Additive across independent drops m = 1..M
    return -0.5 * mean_sq.sum(axis=1) / (tau_m * tau_m)


def _antithetic_normal(rng, n, dim=3, include_mean=True):
    """Low-variance antithetic standard normal draws (plus zero vector if include_mean)."""
    rows = []
    if include_mean and n >= 1:
        rows.append(np.zeros((1, dim), dtype=float))
        rem = n - 1
    else:
        rem = n
    pairs = rem // 2
    if pairs > 0:
        z = rng.normal(size=(pairs, dim))
        rows.append(z)
        rows.append(-z)
    if rem % 2 == 1:
        rows.append(rng.normal(size=(1, dim)))
    return np.vstack(rows) if rows else np.zeros((0, dim), dtype=float)


def _latin_hypercube(rng, n, lo, hi):
    u = np.empty((n, len(lo)), dtype=float)
    for d in range(len(lo)):
        u[:, d] = (rng.permutation(n) + rng.uniform(size=n)) / n
    return lo + (hi - lo) * u


def _fit_shrunk_gaussian(etas, weights, fallback_cov, inflate=1.25, shrink=0.18, min_sd=0.10):
    """Moment-matched Gaussian in logit space with covariance inflation + fallback shrinkage."""
    mu = (etas * weights[:, None]).sum(axis=0)
    diff = etas - mu[None, :]
    emp_cov = (diff * weights[:, None]).T @ diff
    cov = inflate * emp_cov + shrink * fallback_cov + (min_sd * min_sd) * np.eye(3)
    cov = 0.5 * (cov + cov.T)
    tril = np.linalg.cholesky(cov)
    return mu, tril


def infer_prior_is_tempered(base_world, observations, cfg, tau_m, seed):
    """Tempered blind importance sampling from uniform prior (budget = K physics evals)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    k = cfg["abduction_budget"]
    thetas = _latin_hypercube(rng, k, lo, hi)
    log_lik = tempered_physics_log_likelihood(base_world, observations, thetas, tau_m)
    weights, ess = _normalize_log_weights(log_lik)
    return thetas, weights, ess


def infer_map_opt_tempered(base_world, observations, cfg, tau_m, seed):
    """Matched-budget 24-eval coordinate/pattern MAP search over M >= 1 drops."""
    lo, hi = prior_bounds(cfg)
    mid = prior_midpoint(cfg)
    budget = cfg["abduction_budget"]

    corners = [
        lo + (hi - lo) * np.array([a, b, c])
        for a in (0.25, 0.75)
        for b in (0.25, 0.75)
        for c in (0.25, 0.75)
    ]
    init = np.vstack([mid, corners])  # 9 evals
    ll = tempered_physics_log_likelihood(base_world, observations, init, tau_m)
    best_idx = int(np.argmax(ll))
    best_theta = init[best_idx].copy()
    best_ll = float(ll[best_idx])
    used = len(init)

    step = 0.20 * (hi - lo)
    while used < budget:
        cands = []
        for d in range(3):
            for sgn in (-1.0, 1.0):
                cand = best_theta.copy()
                cand[d] = np.clip(cand[d] + sgn * step[d], lo[d], hi[d])
                cands.append(cand)
        cands = np.asarray(cands[: budget - used])
        c_ll = tempered_physics_log_likelihood(base_world, observations, cands, tau_m)
        used += len(cands)
        j = int(np.argmax(c_ll))
        if c_ll[j] > best_ll:
            best_ll = float(c_ll[j])
            best_theta = cands[j].copy()
        else:
            step *= 0.45

    return best_theta[None, :], np.array([1.0]), 1.0


def _run_two_round_mis_smc(
    base_world,
    observations,
    lo,
    hi,
    tau_m,
    k1,
    k2,
    q1_params,
    w_prior_r1,
    w_prior_r2,
    rng,
):
    """Exact 2-round adaptive balance-heuristic Multiple Importance Sampling (MIS-SMC).

    If q1_params is None: Round 1 draws purely from the uniform prior (prior_smc).
    If q1_params = (mu1, tril1): Round 1 draws from defensive mixture (1-w1)*N(mu1, S1) + w1*prior (gnn_smc).
    Round 2 fits a shrunk Gaussian around Round 1's weighted posterior, draws k2 particles from a
    defensive mixture, and combines ALL k1 + k2 particles via exact balance-heuristic MIS weights.
    """
    # --- Round 1 ---
    if q1_params is None:
        thetas1 = _latin_hypercube(rng, k1, lo, hi)
        etas1 = params_to_logit(thetas1, lo, hi)
        fallback_cov = np.diag([1.25 ** 2, 1.25 ** 2, 1.25 ** 2])
    else:
        mu1, tril1 = q1_params
        n_p1 = max(2, int(round(k1 * w_prior_r1)))
        n_g1 = k1 - n_p1
        z1 = _antithetic_normal(rng, n_g1, dim=3, include_mean=True)
        etas_g1 = mu1[None, :] + z1 @ tril1.T
        thetas_p1 = _latin_hypercube(rng, n_p1, lo, hi)
        etas_p1 = params_to_logit(thetas_p1, lo, hi)
        etas1 = np.vstack([etas_g1, etas_p1])
        thetas1 = logit_to_params(etas1, lo, hi)
        fallback_cov = tril1 @ tril1.T

    def log_q1(etas):
        lp = logit_uniform_log_prior(etas)
        if q1_params is None:
            return lp
        mu1, tril1 = q1_params
        lg = gaussian_cholesky_log_prob(etas, mu1, tril1)
        return np.logaddexp(math.log(1.0 - w_prior_r1) + lg, math.log(w_prior_r1) + lp)

    ll1 = tempered_physics_log_likelihood(base_world, observations, thetas1, tau_m)
    lp1 = logit_uniform_log_prior(etas1)
    w1, ess1 = _normalize_log_weights(ll1 + lp1 - log_q1(etas1))

    # --- Round 2 proposal fit ---
    mu2, tril2 = _fit_shrunk_gaussian(etas1, w1, fallback_cov=fallback_cov)
    n_p2 = max(1, int(round(k2 * w_prior_r2)))
    n_g2 = k2 - n_p2
    z2 = _antithetic_normal(rng, n_g2, dim=3, include_mean=True)
    etas_g2 = mu2[None, :] + z2 @ tril2.T
    thetas_p2 = _latin_hypercube(rng, n_p2, lo, hi)
    etas_p2 = params_to_logit(thetas_p2, lo, hi)
    etas2 = np.vstack([etas_g2, etas_p2])
    thetas2 = logit_to_params(etas2, lo, hi)

    def log_q2(etas):
        lp = logit_uniform_log_prior(etas)
        lg = gaussian_cholesky_log_prob(etas, mu2, tril2)
        return np.logaddexp(math.log(1.0 - w_prior_r2) + lg, math.log(w_prior_r2) + lp)

    ll2 = tempered_physics_log_likelihood(base_world, observations, thetas2, tau_m)

    # --- Exact Balance-Heuristic MIS over all k1 + k2 particles ---
    etas_all = np.vstack([etas1, etas2])
    thetas_all = np.vstack([thetas1, thetas2])
    ll_all = np.concatenate([ll1, ll2])
    lp_all = logit_uniform_log_prior(etas_all)

    alpha1 = k1 / float(k1 + k2)
    alpha2 = k2 / float(k1 + k2)
    log_q_mix = np.logaddexp(math.log(alpha1) + log_q1(etas_all), math.log(alpha2) + log_q2(etas_all))
    log_w = ll_all + lp_all - log_q_mix
    weights, ess = _normalize_log_weights(log_w)
    return thetas_all, weights, ess, {"ess_r1": ess1, "mu2": mu2, "tril2": tril2}


def infer_prior_smc(base_world, observations, cfg, tau_m, seed):
    """Matched analytic control: 2-round adaptive balance-heuristic MIS-SMC from uniform prior."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    thetas, weights, ess, meta = _run_two_round_mis_smc(
        base_world=base_world,
        observations=observations,
        lo=lo,
        hi=hi,
        tau_m=tau_m,
        k1=cfg["smc_round1_particles"],
        k2=cfg["smc_round2_particles"],
        q1_params=None,
        w_prior_r1=1.0,
        w_prior_r2=cfg["defensive_prior_weight_r2"],
        rng=rng,
    )
    return thetas, weights, ess, meta


def infer_gnn_smc(model, graph, base_world, observations, cfg, tau_m, seed, prior_override=None):
    """Event-Graph GNN defensive proposal + 2-round adaptive balance-heuristic MIS-SMC."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    if prior_override is None:
        mu1, tril1 = predict_posterior(model, graph)
    else:
        mu1, tril1 = prior_override
    thetas, weights, ess, meta = _run_two_round_mis_smc(
        base_world=base_world,
        observations=observations,
        lo=lo,
        hi=hi,
        tau_m=tau_m,
        k1=cfg["smc_round1_particles"],
        k2=cfg["smc_round2_particles"],
        q1_params=(mu1, tril1),
        w_prior_r1=cfg["defensive_prior_weight_r1"],
        w_prior_r2=cfg["defensive_prior_weight_r2"],
        rng=rng,
    )
    meta["gnn_mu"] = mu1
    meta["gnn_tril"] = tril1
    return thetas, weights, ess, meta


def infer_gnn_amortized_antithetic(model, graph, cfg, seed):
    """Amortized Event-Graph GNN posterior with antithetic Cholesky draws (0 physics evals)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    mu, tril = predict_posterior(model, graph)
    m = cfg["rollout_particles"]
    z = _antithetic_normal(rng, m, dim=3, include_mean=True)
    etas = mu[None, :] + z @ tril.T
    thetas = logit_to_params(etas, lo, hi)
    weights = np.full(m, 1.0 / m, dtype=float)
    return thetas, weights, float(m), (mu, tril)


def select_eig_probe(rollout, grid):
    """Bayesian Optimal Experimental Design (BALD / trajectory-variance EIG) for 1 active probe.

    Picks candidate shift u != 0 maximizing posterior predictive variance of receiver trajectory
    (+ 0.25x striker trajectory variance), naturally targeting informative receiver-contact regimes
    when receiver mass/restitution are uncertain.
    """
    paths = rollout["paths"]  # (M, E, 121, 2, 2)
    mean_path = rollout["mean_path"]  # (E, 121, 2, 2)
    # Use equal or rollout weights? rollout["mean_path"] was weighted; recover variance via weighted residuals
    # We store weights in rollout if provided, else infer from paths vs mean_path cleanly via caller.
    weights = rollout.get("weights")
    if weights is None:
        weights = np.full(len(paths), 1.0 / len(paths), dtype=float)
    diff_sq = ((paths - mean_path[None, ...]) ** 2).sum(axis=-1)  # (M, E, 121, 2)
    # Average over frames; weight receiver 1.0 and striker 0.25
    recv_var = (diff_sq[:, :, :, 1].mean(axis=2) * weights[:, None]).sum(axis=0)  # (E,)
    strik_var = (diff_sq[:, :, :, 0].mean(axis=2) * weights[:, None]).sum(axis=0)  # (E,)
    scores = recv_var + 0.25 * strik_var

    # Exclude u = 0 (already observed!)
    non_zero = np.abs(grid) > 1e-6
    masked = np.where(non_zero, scores, -1.0)
    idx = int(np.argmax(masked))
    return idx, float(grid[idx]), scores


def observe_probe_drop(base_world, true_params, u_probe, parent_seed, cfg):
    """Run ONE real 1920 Hz Pymunk probe drop at u_probe and return noisy 60 Hz positions + touch flag."""
    true_world = apply_world_params(base_world, true_params)
    xy_full, events, travel = release(true_world, float(u_probe), 1920)
    xy_clean = xy_full[::32]  # (121, 2, 2)
    rng = np.random.default_rng(parent_seed + 3900000 + int(round(u_probe * 1e6)))
    obs_xy = xy_clean + rng.normal(0.0, cfg["sigma_obs_m"], size=xy_clean.shape)
    return {
        "u_probe": float(u_probe),
        "obs_xy": obs_xy,
        "clean_xy": xy_clean,
        "travel_m": float(travel),
        "receiver_touched": "transfer" in events,
    }


def rollout_with_weights(base_world, grid, thetas, weights, m_keep):
    """Compress to top-m_keep particles, batch-rollout, and attach exact particle weights."""
    th, w = compress_particles(thetas, weights, m_keep)
    ro = rollout_posterior_edits(base_world, grid, th, w)
    ro["thetas"] = th
    ro["weights"] = w
    return ro
