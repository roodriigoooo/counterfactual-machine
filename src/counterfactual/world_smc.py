"""Phase 3A + 3B + 3C: sqrt(M)-Tempered Block-MIS-SMC and Multi-DOF Active EIG Probing for N-body worlds."""

from __future__ import annotations

import math

import numpy as np

from .entity_abducer import (
    block_cholesky_log_prob,
    block_slices,
    logit_uniform_log_prior_vec,
    logit_vec_to_params,
    params_to_logit_vec,
    sample_block_gaussian,
)
from .world_engine import (
    Intervention,
    WorldParams,
    WorldSpec,
    simulate_adaptive_batch,
)
from .world_scenarios import prior_bounds_world


def _normalize_log_weights(log_w: np.ndarray) -> tuple[np.ndarray, float]:
    m = float(np.max(log_w))
    w = np.exp(log_w - m)
    w /= w.sum()
    ess = float(1.0 / np.sum(w * w))
    return w, ess


def _latin_hypercube(rng: np.random.Generator, n: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    u = np.empty((n, len(lo)), dtype=float)
    for d in range(len(lo)):
        u[:, d] = (rng.permutation(n) + rng.uniform(size=n)) / n
    return lo + (hi - lo) * u


def tempered_world_log_likelihood(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    thetas: np.ndarray,
    tau_1: float,
    *,
    scale_by_sqrt_m: bool = True,
    striker_mass: float | None = None,
    hz: int = 1920,
    striker_prefix_stops: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Scale-invariant tempered Gaussian log-likelihood over M >= 1 observed drops on an N-body world.

    The loss sums body errors and averages over frames. Scaling by sqrt(M) also averages over
    drops. Optional prefix stops omit positions already used by the launch
    likelihood, retaining the full-frame normalization for a common temperature.
    """
    if not observations or tau_1 <= 0:
        raise ValueError("Expected observed drops and a positive temperature")
    k = len(thetas)
    m = len(observations)
    n = base_world.n_bodies

    edits_flat: list[Intervention] = []
    params_flat: list[WorldParams] = []
    for theta in thetas:
        wp = WorldParams.from_vector(theta, n, base_world.bodies[0].mass if striker_mass is None else striker_mass)
        for edit, _obs in observations:
            edits_flat.append(edit)
            params_flat.append(wp)

    paths, _, _ = simulate_adaptive_batch(base_world, edits_flat, params_flat, hz=hz, record_events=False)
    paths = paths.reshape(k, m, *paths.shape[1:])  # (K, M, T, N, 2)
    obs_stack = np.stack([obs for _, obs in observations], axis=0)  # (M, T, N, 2)

    sq_dist = ((paths - obs_stack[None, ...]) ** 2).sum(axis=-1)  # (K, M, T, N)
    if striker_prefix_stops is not None:
        if len(striker_prefix_stops) != m:
            raise ValueError("Expected one launch prefix per observation")
        for j, stop in enumerate(striker_prefix_stops):
            if not 0 <= stop <= sq_dist.shape[2]:
                raise ValueError("Launch prefix outside the observed frames")
            sq_dist[:, j, :stop, 0] = 0.0
    # Average over frames T, SUM over bodies N so stationary resting bodies never dilute moving-body signal!
    body_sum_mse = sq_dist.mean(axis=2).sum(axis=2)  # (K, M)
    tau_eff = tau_1 * math.sqrt(float(m)) if scale_by_sqrt_m else tau_1
    return -0.5 * body_sum_mse.sum(axis=1) / (tau_eff * tau_eff)


def _fit_shrunk_block_gaussian(
    etas: np.ndarray,
    weights: np.ndarray,
    n_bodies: int,
    fallback_covs: list[np.ndarray],
    inflate: float = 1.25,
    shrink: float = 0.20,
    min_sd: float = 0.10,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit well-conditioned per-block (2x2 / 3x3) moment-matched Gaussians in logit space."""
    slices = block_slices(n_bodies, fix_striker_mass=etas.shape[1] == 3 * n_bodies + 1)
    mus_out: list[np.ndarray] = []
    trils_out: list[np.ndarray] = []
    for (s0, s1), fb in zip(slices, fallback_covs):
        d = s1 - s0
        eb = etas[:, s0:s1]
        mu = (eb * weights[:, None]).sum(axis=0)
        diff = eb - mu[None, :]
        emp_cov = (diff * weights[:, None]).T @ diff
        cov = inflate * emp_cov + shrink * fb + (min_sd * min_sd) * np.eye(d)
        cov = 0.5 * (cov + cov.T)
        tril = np.linalg.cholesky(cov)
        mus_out.append(mu)
        trils_out.append(tril)
    return mus_out, trils_out


def _run_two_round_world_smc(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    lo: np.ndarray,
    hi: np.ndarray,
    tau_1: float,
    k1: int,
    k2: int,
    q1_blocks: tuple[list[np.ndarray], list[np.ndarray]] | None,
    w_prior_r1: float,
    w_prior_r2: float,
    rng: np.random.Generator,
    *,
    scale_by_sqrt_m: bool = True,
    proposal_inflate: float = 1.05,
    striker_mass: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Use learned or prior proposals for the same tempered physical posterior."""
    n = base_world.n_bodies
    slices = block_slices(n, fix_striker_mass=len(lo) == 3 * n + 1)

    # --- Round 1 ---
    if q1_blocks is None:
        thetas1 = _latin_hypercube(rng, k1, lo, hi)
        etas1 = params_to_logit_vec(thetas1, lo, hi, eps=np.finfo(float).eps)
        fallback_covs = [np.eye(s1 - s0) * (1.25 ** 2) for s0, s1 in slices]
        q1_trils_eff = None
        q1_mus = None
    else:
        q1_mus, q1_trils = q1_blocks
        q1_trils_eff = [L * proposal_inflate for L in q1_trils]
        n_p1 = max(1, int(round(k1 * w_prior_r1)))
        w_prior_r1 = n_p1 / k1
        n_g1 = k1 - n_p1
        etas_g1 = sample_block_gaussian(
            rng, n_g1, q1_mus, q1_trils_eff, include_mean=False, antithetic=True, scale_inflate=1.0
        )
        thetas_p1 = _latin_hypercube(rng, n_p1, lo, hi)
        etas_p1 = params_to_logit_vec(thetas_p1, lo, hi, eps=np.finfo(float).eps)
        etas1 = np.vstack([etas_g1, etas_p1])
        thetas1 = logit_vec_to_params(etas1, lo, hi)
        fallback_covs = [L @ L.T for L in q1_trils_eff]

    def log_q1(etas: np.ndarray) -> np.ndarray:
        lp = logit_uniform_log_prior_vec(etas)
        if q1_blocks is None:
            return lp
        lg = block_cholesky_log_prob(etas, q1_mus, q1_trils_eff)
        return np.logaddexp(math.log(1.0 - w_prior_r1) + lg, math.log(w_prior_r1) + lp)

    ll1 = tempered_world_log_likelihood(
        base_world,
        observations,
        thetas1,
        tau_1,
        scale_by_sqrt_m=scale_by_sqrt_m,
        striker_mass=striker_mass,
    )
    # Correct the first proposal before fitting the second.
    w1, ess1 = _normalize_log_weights(ll1 + logit_uniform_log_prior_vec(etas1) - log_q1(etas1))

    # --- Round 2 block-Gaussian proposal fit ---
    mu2_blocks, L2_blocks = _fit_shrunk_block_gaussian(
        etas1, w1, n, fallback_covs, inflate=1.10, shrink=0.25
    )
    if q1_blocks is None:
        n_p2 = max(1, int(round(k2 * w_prior_r2)))
        w_prior_r2 = n_p2 / k2
        n_g2 = k2 - n_p2
        etas_g2 = sample_block_gaussian(
            rng, n_g2, mu2_blocks, L2_blocks, include_mean=False, antithetic=True, scale_inflate=1.0
        )
        thetas_p2 = _latin_hypercube(rng, n_p2, lo, hi)
        etas_p2 = params_to_logit_vec(thetas_p2, lo, hi, eps=np.finfo(float).eps)
        etas2 = np.vstack([etas_g2, etas_p2])
    else:
        etas2 = sample_block_gaussian(
            rng, k2, mu2_blocks, L2_blocks, include_mean=False, antithetic=True, scale_inflate=1.0
        )
    thetas2 = logit_vec_to_params(etas2, lo, hi)

    def log_q2(etas: np.ndarray) -> np.ndarray:
        lg = block_cholesky_log_prob(etas, mu2_blocks, L2_blocks)
        if q1_blocks is None:
            lp = logit_uniform_log_prior_vec(etas)
            return np.logaddexp(math.log(1.0 - w_prior_r2) + lg, math.log(w_prior_r2) + lp)
        return lg

    ll2 = tempered_world_log_likelihood(
        base_world,
        observations,
        thetas2,
        tau_1,
        scale_by_sqrt_m=scale_by_sqrt_m,
        striker_mass=striker_mass,
    )

    # --- Exact Balance-Heuristic MIS over all k1 + k2 particles ---
    etas_all = np.vstack([etas1, etas2])
    thetas_all = np.vstack([thetas1, thetas2])
    ll_all = np.concatenate([ll1, ll2])

    alpha1 = k1 / float(k1 + k2)
    alpha2 = k2 / float(k1 + k2)
    lq1_all = log_q1(etas_all)
    lq2_all = log_q2(etas_all)
    log_q_mix = np.logaddexp(math.log(alpha1) + lq1_all, math.log(alpha2) + lq2_all)
    # Both proposals integrate the same prior times the tempered likelihood.
    log_w = ll_all + logit_uniform_log_prior_vec(etas_all) - log_q_mix
    weights, ess = _normalize_log_weights(log_w)
    return thetas_all, weights, ess, {"ess_r1": ess1}


def infer_world_prior_is(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    cfg: dict,
    tau_1: float,
    seed: int,
    prior_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(base_world.n_bodies, prior_cfg)
    k = int(cfg["abduction_budget"])
    thetas = _latin_hypercube(rng, k, lo, hi)
    ll = tempered_world_log_likelihood(
        base_world, observations, thetas, tau_1, striker_mass=(prior_cfg or {}).get("striker_mass")
    )
    w, ess = _normalize_log_weights(ll)
    return thetas, w, ess


def infer_world_map_opt(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    cfg: dict,
    tau_1: float,
    seed: int,
    prior_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Matched-budget derivative-free randomized pattern MAP search in R^(3N+1)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(base_world.n_bodies, prior_cfg)
    mid = 0.5 * (lo + hi)
    striker_mass = (prior_cfg or {}).get("striker_mass")
    budget = int(cfg["abduction_budget"])
    dim = len(lo)

    # Stage 1 (8 evals): midpoint + 7 Latin-hypercube exploratory probes
    n_init = min(8, budget)
    init = np.vstack([mid[None, :], _latin_hypercube(rng, n_init - 1, lo, hi)])
    ll = tempered_world_log_likelihood(base_world, observations, init, tau_1, striker_mass=striker_mass)
    best_idx = int(np.argmax(ll))
    best_theta = init[best_idx].copy()
    best_ll = float(ll[best_idx])
    used = len(init)

    # Stage 2 (remaining evals): shrinking random orthogonal/coordinate perturbations around best
    step = 0.22 * (hi - lo)
    while used < budget:
        batch_n = min(4, budget - used)
        dirs = rng.normal(size=(batch_n, dim))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-8)
        cands = np.clip(best_theta[None, :] + dirs * step[None, :] * math.sqrt(dim / 3.0), lo[None, :], hi[None, :])
        c_ll = tempered_world_log_likelihood(base_world, observations, cands, tau_1, striker_mass=striker_mass)
        used += len(cands)
        j = int(np.argmax(c_ll))
        if c_ll[j] > best_ll:
            best_ll = float(c_ll[j])
            best_theta = cands[j].copy()
        else:
            step *= 0.55

    return best_theta[None, :], np.array([1.0], dtype=float), 1.0


def infer_world_gnn_amortized(
    base_world: WorldSpec,
    q_blocks: tuple[list[np.ndarray], list[np.ndarray]],
    cfg: dict,
    seed: int,
    prior_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure amortized Entity-Event Graph GNN posterior (0 physics evals at observed drops!)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(base_world.n_bodies, prior_cfg)
    m = int(cfg["rollout_particles"])
    etas = sample_block_gaussian(rng, m, q_blocks[0], q_blocks[1], include_mean=True, antithetic=True)
    thetas = logit_vec_to_params(etas, lo, hi)
    weights = np.full(m, 1.0 / m, dtype=float)
    return thetas, weights, float(m)


def infer_world_prior_smc(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    cfg: dict,
    tau_1: float,
    seed: int,
    prior_cfg: dict | None = None,
    *,
    scale_by_sqrt_m: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(base_world.n_bodies, prior_cfg)
    return _run_two_round_world_smc(
        base_world=base_world,
        observations=observations,
        lo=lo,
        hi=hi,
        tau_1=tau_1,
        k1=int(cfg["smc_round1_particles"]),
        k2=int(cfg["smc_round2_particles"]),
        q1_blocks=None,
        w_prior_r1=1.0,
        striker_mass=(prior_cfg or {}).get("striker_mass"),
        w_prior_r2=float(cfg["defensive_prior_weight_r2"]),
        rng=rng,
        scale_by_sqrt_m=scale_by_sqrt_m,
    )


def infer_world_gnn_smc(
    base_world: WorldSpec,
    observations: list[tuple[Intervention, np.ndarray]],
    q_blocks: tuple[list[np.ndarray], list[np.ndarray]],
    cfg: dict,
    tau_1: float,
    seed: int,
    prior_cfg: dict | None = None,
    *,
    scale_by_sqrt_m: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(base_world.n_bodies, prior_cfg)
    return _run_two_round_world_smc(
        base_world=base_world,
        observations=observations,
        lo=lo,
        hi=hi,
        tau_1=tau_1,
        k1=int(cfg["smc_round1_particles"]),
        k2=int(cfg["smc_round2_particles"]),
        q1_blocks=q_blocks,
        w_prior_r1=float(cfg["defensive_prior_weight_r1"]),
        striker_mass=(prior_cfg or {}).get("striker_mass"),
        w_prior_r2=float(cfg["defensive_prior_weight_r2"]),
        rng=rng,
        scale_by_sqrt_m=scale_by_sqrt_m,
        proposal_inflate=float(cfg.get("proposal_inflate", 1.10)),
    )


def compress_world_particles(thetas: np.ndarray, weights: np.ndarray, m_keep: int) -> tuple[np.ndarray, np.ndarray]:
    if len(thetas) <= m_keep:
        return thetas, weights / weights.sum()
    idx = np.argsort(weights)[-m_keep:]
    w = weights[idx]
    return thetas[idx], w / w.sum()


def rollout_world_posterior(
    base_world: WorldSpec,
    menu: list[Intervention],
    thetas: np.ndarray,
    weights: np.ndarray,
    m_keep: int,
    *,
    hz: int = 1920,
    striker_mass: float | None = None,
) -> dict:
    """Compress posterior to top-m_keep particles and batch-rollout across all E multi-DOF edits."""
    th, w = compress_world_particles(thetas, weights, m_keep)
    m, e = len(th), len(menu)
    n = base_world.n_bodies

    edits_flat: list[Intervention] = []
    params_flat: list[WorldParams] = []
    for theta in th:
        wp = WorldParams.from_vector(theta, n, base_world.bodies[0].mass if striker_mass is None else striker_mass)
        for edit in menu:
            edits_flat.append(edit)
            params_flat.append(wp)

    paths, pairs_list, _ = simulate_adaptive_batch(base_world, edits_flat, params_flat, hz=hz, record_events=False)
    paths = paths.reshape(m, e, *paths.shape[1:])  # (M, E, T, N, 2)

    mean_path = (paths * w[:, None, None, None, None]).sum(axis=0)  # (E, T, N, 2)
    # Per-edit, per-body displacement of final state from initial state
    init_xy = paths[:, :, 0, :, :]  # (M, E, N, 2)
    disp = np.linalg.norm(paths - init_xy[:, :, None, :, :], axis=-1).max(axis=2)  # (M, E, N)
    mean_disp = (disp * w[:, None, None]).sum(axis=0)  # (E, N)
    sd_disp = np.sqrt(np.maximum((((disp - mean_disp[None, :, :]) ** 2) * w[:, None, None]).sum(axis=0), 0.0))

    # Per-edit total target-body displacement summary (for whole-parent conformal intervals!)
    target_disp = disp[:, :, 1:].mean(axis=-1)  # (M, E)
    mean_target_disp = (target_disp * w[:, None]).sum(axis=0)  # (E,)
    sd_target_disp = np.sqrt(
        np.maximum((((target_disp - mean_target_disp[None, :]) ** 2) * w[:, None]).sum(axis=0), 0.0)
    )

    # Per-edit posterior predictive path spread (m)
    diff_sq = ((paths - mean_path[None, ...]) ** 2).sum(axis=-1)  # (M, E, T, N)
    path_var = np.einsum("p,petn->etn", w, diff_sq)  # trace of xy covariance, in m²
    pred_sd_m = np.sqrt(path_var.mean(axis=(1, 2)))

    return {
        "paths": paths,
        "mean_path": mean_path,
        "thetas": th,
        "weights": w,
        "mean_disp": mean_disp,
        "sd_disp": sd_disp,
        "mean_target_disp": mean_target_disp,
        "sd_target_disp": sd_target_disp,
        "pred_sd_m": pred_sd_m,
        "path_var": path_var,
        "pairs_list": pairs_list,
    }


def trajectory_tube(rollout: dict, quantile: float) -> tuple[np.ndarray, np.ndarray]:
    """Centers and Euclidean radii (edit, frame, body) at a parent-calibrated quantile."""
    return rollout["mean_path"], quantile * np.maximum(np.sqrt(rollout["path_var"]), 0.008)


def select_multidof_eig_probe(
    rollout: dict,
    menu: list[Intervention],
    exclude_indices: set[int] | None = None,
) -> tuple[int, Intervention, np.ndarray]:
    """Maximize weighted predictive trajectory variance (an EIG proxy, not mutual information)."""
    # Receivers share unit weight; striker has weight 0.25. Average across frames.
    var = rollout["path_var"]
    scores = var[:, :, 1:].mean(axis=(1, 2)) + 0.25 * var[:, :, 0].mean(axis=1)

    excluded = {i for i, edit in enumerate(menu) if edit.kind == "none"} | set(exclude_indices or ())
    if not any(i not in excluded for i in range(len(menu))):
        raise ValueError("No eligible probe remains")
    masked = scores.copy()
    for idx in excluded:
        if 0 <= idx < len(masked):
            masked[idx] = -1.0
    best_idx = int(np.argmax(masked))
    return best_idx, menu[best_idx], scores
