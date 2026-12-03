"""Phase 3 Structural Generalization Study: N-body Engine Audit, Zero-Shot N=2..3 -> N=4..5 Abduction,
sqrt(M)-Tempered Block-MIS-SMC, Multi-DOF Active EIG Probing, and Simultaneous Conformal Bands.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .edit_manifold import calibrate_conformal
from .entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
    train_entity_abducer,
)
from .relay_probability import estimate as bootstrap_estimate
from .world_engine import (
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)
from .world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    prior_midpoint_world,
    sample_world_params,
)
from .world_smc import (
    infer_world_gnn_amortized,
    infer_world_gnn_smc,
    infer_world_map_opt,
    infer_world_prior_is,
    infer_world_prior_smc,
    rollout_world_posterior,
    select_multidof_eig_probe,
)

# Worker-local model cache to avoid repeated serialization overhead
_WORKER_MODELS: dict[int, EntityEventGraphAbducer] = {}
_WORKER_CFG: dict = {}


def _init_eval_worker(model_states: dict[int, dict], cfg: dict):
    global _WORKER_MODELS, _WORKER_CFG
    torch.set_num_threads(1)
    _WORKER_CFG = cfg
    _WORKER_MODELS = {}
    for seed, state in model_states.items():
        m = EntityEventGraphAbducer.from_config(cfg)
        m.load_state_dict({k: torch.as_tensor(v) for k, v in state.items()})
        m.eval()
        _WORKER_MODELS[int(seed)] = m


def _build_parent_record(args):
    """Generate one parent world, true hidden parameters, passive/extra observations, and (if test/cal) GT sweep."""
    seed, n_bodies, split_name, cfg = args
    torch.set_num_threads(1)
    prior_cfg = cfg["prior"]
    sigma_obs = float(cfg["sigma_obs_m"])

    base_world, menu = generate_cascade_world(seed, n_bodies, require_interactive=True)
    rng_p = np.random.default_rng(seed + 777000)
    true_params = sample_world_params(rng_p, n_bodies, prior_cfg)
    anchor = prior_cfg.get("striker_mass", 1.0)
    true_vec = true_params.to_vector(fix_striker_mass=anchor is not None)
    if anchor is not None and base_world.bodies[0].mass != anchor:
        base_world = replace(base_world, bodies=(replace(base_world.bodies[0], mass=anchor), *base_world.bodies[1:]))

    # Always observe drop 0 (passive identity edit) via ground-truth 1920 Hz Pymunk
    obs0 = observe_world_drop(base_world, true_params, menu[0], obs_seed=seed + 1100000, sigma_obs_m=sigma_obs, hz=1920)
    drop0 = encode_world_drop(base_world, menu[0], obs0["obs_xy"], prior_cfg)

    rec = {
        "seed": seed,
        "n_bodies": n_bodies,
        "split": split_name,
        "base_world": base_world,
        "menu": menu,
        "true_params": true_params,
        "true_vec": true_vec,
        "obs0": obs0,
        "drops": [drop0],
    }

    if split_name in ("fit", "val"):
        # Observe 2 extra diverse multi-DOF drops for multi-drop permutation-invariant training/validation
        rng_d = np.random.default_rng(seed + 2200000)
        extra_indices = rng_d.choice(np.arange(1, len(menu)), size=2, replace=False)
        for j, e_idx in enumerate(extra_indices):
            ob = observe_world_drop(
                base_world,
                true_params,
                menu[int(e_idx)],
                obs_seed=seed + 2300000 + j * 1000,
                sigma_obs_m=sigma_obs,
                hz=1920,
            )
            rec["drops"].append(encode_world_drop(base_world, menu[int(e_idx)], ob["obs_xy"], prior_cfg))
        if split_name == "val":
            # Full 15-edit 1920 Hz Pymunk GT on val for tau calibration
            gt_paths, gt_pairs = _run_gt_sweep(base_world, menu, true_params, hz=1920)
            rec["gt_paths_1920"] = gt_paths
            rec["gt_pairs_1920"] = gt_pairs
    else:
        # cal and test: full 15-edit 1920 Hz Pymunk ground-truth sweep
        gt_paths, gt_pairs = _run_gt_sweep(base_world, menu, true_params, hz=1920)
        rec["gt_paths_1920"] = gt_paths
        rec["gt_pairs_1920"] = gt_pairs
        # Precompute noisy probe observations for ALL 14 non-zero edits so active probing is deterministic & fast
        probe_obs = {}
        for idx in range(1, len(menu)):
            rng_n = np.random.default_rng(seed + 3900000 + idx * 97)
            clean_xy = gt_paths[idx]
            obs_xy = clean_xy + rng_n.normal(0.0, sigma_obs, size=clean_xy.shape)
            touched = sorted({b for pair in gt_pairs[idx].keys() for b in pair})
            probe_obs[idx] = {
                "edit": menu[idx],
                "obs_xy": obs_xy,
                "clean_xy": clean_xy,
                "first_pairs": gt_pairs[idx],
                "touched_bodies": touched,
            }
        rec["probe_obs"] = probe_obs

    return rec


def _run_gt_sweep(base_world, menu, true_params, hz=1920):
    paths = []
    pairs_list = []
    for edit in menu:
        w = apply_world_params(apply_intervention(base_world, edit), true_params)
        p, fp = simulate_pymunk(w, hz=hz)
        paths.append(p)
        pairs_list.append(fp)
    return np.stack(paths, axis=0), pairs_list  # (E, 121, N, 2)


def _train_seed_worker(args):
    seed, fit_light, val_light, cfg = args
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    model, best_val, val_hist = train_entity_abducer(
        fit_light, val_light, cfg, seed=seed, prior_cfg=cfg["prior"]
    )
    dt = time.perf_counter() - t0
    state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    return seed, state, best_val, val_hist, dt


def _param_errors(post_mean_vec: np.ndarray, true_vec: np.ndarray, n_bodies: int, touched_targets: set[int]) -> dict:
    """Compute decomposed MAE for global (g, drag) and per-body (mass, e, mu)."""
    g_err = abs(float(post_mean_vec[0] - true_vec[0]))
    drag_err = abs(float(post_mean_vec[1] - true_vec[1]))

    err = np.abs(post_mean_vec[2:] - true_vec[2:])
    # Insert a missing value for the anchored striker rather than averaging a spurious zero.
    if len(err) == 3 * n_bodies - 1:
        err = np.r_[np.nan, err]
    mass, e_errs, mu_errs = err.reshape(n_bodies, 3).T
    touched_mass_errs = mass[sorted(touched_targets)]

    return {
        "g_mae": g_err,
        "drag_mae": drag_err,
        "mass_all_mae": float(np.nanmean(mass)),
        "mass_touched_mae": float(np.mean(touched_mass_errs)) if len(touched_mass_errs) else None,
        "e_mae": float(np.mean(e_errs)),
        "mu_mae": float(np.mean(mu_errs)),
    }


def _trajectory_metrics(pred_mean_paths: np.ndarray, gt_paths: np.ndarray, eval_indices: list[int]) -> dict:
    """Compute unseen-edit all-body and target-body trajectory RMSE (mm) and target displacement MAE (mm)."""
    p = pred_mean_paths[eval_indices]  # (E_eval, T, N, 2)
    g = gt_paths[eval_indices]
    sq_dist = np.sum((p - g) ** 2, axis=-1)  # (E_eval, T, N)
    all_rmse_mm = float(np.sqrt(np.mean(sq_dist)) * 1000.0)
    target_rmse_mm = float(np.sqrt(np.mean(sq_dist[:, :, 1:])) * 1000.0)

    # Target displacement MAE (mm)
    p_disp = np.linalg.norm(p - p[:, 0:1, :, :], axis=-1).max(axis=1)[:, 1:].mean(axis=-1)
    g_disp = np.linalg.norm(g - g[:, 0:1, :, :], axis=-1).max(axis=1)[:, 1:].mean(axis=-1)
    disp_mae_mm = float(np.mean(np.abs(p_disp - g_disp)) * 1000.0)
    return {
        "all_rmse_mm": all_rmse_mm,
        "target_rmse_mm": target_rmse_mm,
        "disp_mae_mm": disp_mae_mm,
    }


def _conformal_parent_score(ro: dict, gt_paths: np.ndarray, eval_indices: list[int]) -> float:
    """Whole-parent simultaneous normalized residual on per-edit mean target displacement (m)."""
    g = gt_paths[eval_indices]
    g_disp = np.linalg.norm(g - g[:, 0:1, :, :], axis=-1).max(axis=1)[:, 1:].mean(axis=-1)
    pred_m = ro["mean_target_disp"][eval_indices]
    pred_sd = np.maximum(ro["sd_target_disp"][eval_indices], 0.008)  # 8 mm floor prevents div-by-zero
    return float(np.max(np.abs(g_disp - pred_m) / pred_sd))


def _eval_tau_worker(args):
    """Evaluate one validation parent across tau_grid for prior_is, prior_smc, and gnn_smc."""
    rec, tau_grid, seeds = args
    cfg = _WORKER_CFG
    base = rec["base_world"]
    menu = rec["menu"]
    gt = rec["gt_paths_1920"]
    obs_list = [(menu[0], rec["obs0"]["obs_xy"])]
    eval_idx = cfg["scoring_indices"]
    menu = [menu[i] for i in eval_idx]
    gt = gt[eval_idx]
    eval_idx = list(range(len(menu)))
    m_keep = int(cfg["rollout_particles"])

    out = {"prior_is": {}, "prior_smc": {}, "gnn_smc": {}}
    # Precompute GNN posteriors for each seed on this val parent
    gnn_qs = {s: predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0]]) for s in seeds}

    for tau in tau_grid:
        # prior_is
        th, w, ess = infer_world_prior_is(base, obs_list, cfg, tau, seed=rec["seed"] + 101, prior_cfg=cfg["prior"])
        ro = rollout_world_posterior(base, menu, th, w, m_keep)
        tm = _trajectory_metrics(ro["mean_path"], gt, eval_idx)
        out["prior_is"][tau] = (tm["all_rmse_mm"], ess)

        # prior_smc
        th, w, ess, _ = infer_world_prior_smc(base, obs_list, cfg, tau, seed=rec["seed"] + 202, prior_cfg=cfg["prior"])
        ro = rollout_world_posterior(base, menu, th, w, m_keep)
        tm = _trajectory_metrics(ro["mean_path"], gt, eval_idx)
        out["prior_smc"][tau] = (tm["all_rmse_mm"], ess)

        # gnn_smc (mean over seeds)
        rmses_g, ess_g = [], []
        for s in seeds:
            th, w, ess_s, _ = infer_world_gnn_smc(
                base, obs_list, gnn_qs[s], cfg, tau, seed=rec["seed"] + 303 + s * 17, prior_cfg=cfg["prior"]
            )
            ro = rollout_world_posterior(base, menu, th, w, m_keep)
            rmses_g.append(_trajectory_metrics(ro["mean_path"], gt, eval_idx)["all_rmse_mm"])
            ess_g.append(ess_s)
        out["gnn_smc"][tau] = (float(np.mean(rmses_g)), float(np.mean(ess_g)))

    return out


def _eval_cal_worker(args):
    """Compute whole-parent simultaneous conformal scores on one ID calibration parent."""
    rec, taus, seeds = args
    cfg = _WORKER_CFG
    base = rec["base_world"]
    menu = rec["menu"]
    gt = rec["gt_paths_1920"]
    obs_list = [(menu[0], rec["obs0"]["obs_xy"])]
    eval_idx = cfg["scoring_indices"]
    m_keep = int(cfg["rollout_particles"])
    prior_cfg = cfg["prior"]

    scores = {}

    # 1. prior_analytic
    mid_v = prior_midpoint_world(base.n_bodies, prior_cfg).to_vector(prior_cfg.get("striker_mass", 1.0) is not None)[None, :]
    ro = rollout_world_posterior(base, menu, mid_v, np.array([1.0]), 1)
    scores["prior_analytic"] = _conformal_parent_score(ro, gt, eval_idx)

    # 2. prior_is
    th, w, _ = infer_world_prior_is(base, obs_list, cfg, taus["prior_is"], seed=rec["seed"] + 11, prior_cfg=prior_cfg)
    ro = rollout_world_posterior(base, menu, th, w, m_keep)
    scores["prior_is"] = _conformal_parent_score(ro, gt, eval_idx)

    # 3. prior_smc
    th, w, _, _ = infer_world_prior_smc(base, obs_list, cfg, taus["prior_smc"], seed=rec["seed"] + 22, prior_cfg=prior_cfg)
    ro = rollout_world_posterior(base, menu, th, w, m_keep)
    scores["prior_smc"] = _conformal_parent_score(ro, gt, eval_idx)

    # 4. Per-seed learned arms: gnn_amortized, gnn_smc, gnn_eig_probe
    scores["gnn_amortized"] = {}
    scores["gnn_smc"] = {}
    scores["gnn_eig_probe"] = {}
    for s in seeds:
        q1 = predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0]])
        th_a, w_a, _ = infer_world_gnn_amortized(base, q1, cfg, seed=rec["seed"] + 33 + s, prior_cfg=prior_cfg)
        ro_a = rollout_world_posterior(base, menu, th_a, w_a, m_keep)
        scores["gnn_amortized"][s] = _conformal_parent_score(ro_a, gt, eval_idx)

        th_g, w_g, _, _ = infer_world_gnn_smc(
            base, obs_list, q1, cfg, taus["gnn_smc"], seed=rec["seed"] + 44 + s, prior_cfg=prior_cfg
        )
        ro_g = rollout_world_posterior(base, menu, th_g, w_g, m_keep)
        scores["gnn_smc"][s] = _conformal_parent_score(ro_g, gt, eval_idx)

        # Active 1-probe EIG conformal score on strictly held-out edits (u != 0, u_probe)
        p_idx, p_edit, _ = select_multidof_eig_probe(ro_g, menu, set(eval_idx))
        obs_p = rec["probe_obs"][p_idx]
        drop_p = encode_world_drop(base, p_edit, obs_p["obs_xy"], prior_cfg)
        q2 = predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0], drop_p])
        obs_pair = [(menu[0], rec["obs0"]["obs_xy"]), (p_edit, obs_p["obs_xy"])]
        th_e, w_e, _, _ = infer_world_gnn_smc(
            base, obs_pair, q2, cfg, taus["gnn_smc"], seed=rec["seed"] + 55 + s, prior_cfg=prior_cfg, scale_by_sqrt_m=True
        )
        ro_e = rollout_world_posterior(base, menu, th_e, w_e, m_keep)
        held_out = [i for i in eval_idx if i != p_idx]
        scores["gnn_eig_probe"][s] = _conformal_parent_score(ro_e, gt, held_out)

    return scores


def _eval_test_parent_worker(args):
    """Evaluate all passive and active arms on one fresh disjoint test parent (N in {2, 3, 4, 5})."""
    rec, taus, q_conf, seeds, capture_gallery = args
    cfg = _WORKER_CFG
    prior_cfg = cfg["prior"]
    base = rec["base_world"]
    menu = rec["menu"]
    gt = rec["gt_paths_1920"]
    true_vec = rec["true_vec"]
    n = base.n_bodies
    obs0 = rec["obs0"]
    obs_list = [(menu[0], obs0["obs_xy"])]
    eval_idx = cfg["scoring_indices"]
    m_keep = int(cfg["rollout_particles"])

    touched_base = {b for b in obs0["touched_bodies"] if b >= 1}

    def _summarize_arm(name, thetas, weights, ess, ro, eval_ids, touched_set, q_val, latency_ms):
        tm = _trajectory_metrics(ro["mean_path"], gt, eval_ids)
        post_mean = (thetas * weights[:, None]).sum(axis=0)
        pe = _param_errors(post_mean, true_vec, n, touched_set)
        res = {
            "all_rmse_mm": tm["all_rmse_mm"],
            "target_rmse_mm": tm["target_rmse_mm"],
            "disp_mae_mm": tm["disp_mae_mm"],
            "ess": float(ess),
            "latency_ms": float(latency_ms),
            **pe,
        }
        if q_val is not None:
            g = gt[eval_ids]
            g_disp = np.linalg.norm(g - g[:, 0:1, :, :], axis=-1).max(axis=1)[:, 1:].mean(axis=-1)
            pred_m = ro["mean_target_disp"][eval_ids]
            pred_sd = np.maximum(ro["sd_target_disp"][eval_ids], 0.008)
            half_m = q_val * pred_sd
            covered = bool(np.all(np.abs(g_disp - pred_m) <= half_m))
            res["conf_covered"] = 1.0 if covered else 0.0
            res["conf_width_mm"] = float(np.median(2.0 * half_m) * 1000.0)
        return res

    out = {
        "seed": rec["seed"],
        "n_bodies": n,
        "touched_base_count": len(touched_base),
        "passive": {},
        "active": {},
    }

    # --- Non-learned passive arms ---
    t0 = time.perf_counter()
    mid_v = prior_midpoint_world(n, prior_cfg).to_vector(prior_cfg.get("striker_mass", 1.0) is not None)[None, :]
    ro_pa = rollout_world_posterior(base, menu, mid_v, np.array([1.0]), 1)
    out["passive"]["prior_analytic"] = _summarize_arm(
        "prior_analytic", mid_v, np.array([1.0]), 1.0, ro_pa, eval_idx, touched_base, q_conf["prior_analytic"], (time.perf_counter() - t0) * 1000.0
    )

    t0 = time.perf_counter()
    th_m, w_m, ess_m = infer_world_map_opt(base, obs_list, cfg, taus["prior_smc"], seed=rec["seed"] + 10, prior_cfg=prior_cfg)
    ro_m = rollout_world_posterior(base, menu, th_m, w_m, 1)
    out["passive"]["map_opt"] = _summarize_arm(
        "map_opt", th_m, w_m, ess_m, ro_m, eval_idx, touched_base, None, (time.perf_counter() - t0) * 1000.0
    )

    t0 = time.perf_counter()
    th_pis, w_pis, ess_pis = infer_world_prior_is(base, obs_list, cfg, taus["prior_is"], seed=rec["seed"] + 20, prior_cfg=prior_cfg)
    ro_pis = rollout_world_posterior(base, menu, th_pis, w_pis, m_keep)
    out["passive"]["prior_is"] = _summarize_arm(
        "prior_is", th_pis, w_pis, ess_pis, ro_pis, eval_idx, touched_base, q_conf["prior_is"], (time.perf_counter() - t0) * 1000.0
    )

    t0 = time.perf_counter()
    th_ps, w_ps, ess_ps, _ = infer_world_prior_smc(base, obs_list, cfg, taus["prior_smc"], seed=rec["seed"] + 30, prior_cfg=prior_cfg)
    ro_ps = rollout_world_posterior(base, menu, th_ps, w_ps, m_keep)
    out["passive"]["prior_smc"] = _summarize_arm(
        "prior_smc", th_ps, w_ps, ess_ps, ro_ps, eval_idx, touched_base, q_conf["prior_smc"], (time.perf_counter() - t0) * 1000.0
    )

    # --- Non-learned active arm: prior_eig_probe ---
    t0 = time.perf_counter()
    p_idx_pr, p_edit_pr, _ = select_multidof_eig_probe(ro_ps, menu, set(eval_idx))
    obs_p_pr = rec["probe_obs"][p_idx_pr]
    obs_pair_pr = [(menu[0], obs0["obs_xy"]), (p_edit_pr, obs_p_pr["obs_xy"])]
    th_pe, w_pe, ess_pe, _ = infer_world_prior_smc(
        base, obs_pair_pr, cfg, taus["prior_smc"], seed=rec["seed"] + 40, prior_cfg=prior_cfg, scale_by_sqrt_m=True
    )
    ro_pe = rollout_world_posterior(base, menu, th_pe, w_pe, m_keep)
    held_pr = [i for i in eval_idx if i != p_idx_pr]
    touched_pr = touched_base | {b for b in obs_p_pr["touched_bodies"] if b >= 1}
    res_pe = _summarize_arm(
        "prior_eig_probe", th_pe, w_pe, ess_pe, ro_pe, held_pr, touched_pr, None, (time.perf_counter() - t0) * 1000.0
    )
    res_pe["new_targets_discovered"] = len(touched_pr - touched_base)
    res_pe["probe_kind"] = p_edit_pr.kind
    out["active"]["prior_eig_probe"] = res_pe

    # --- Learned arms across all 3 seeds ---
    for arm in ("gnn_amortized", "gnn_smc"):
        out["passive"][arm] = {}
    for arm in ("random_probe", "gnn_eig_probe", "gnn_eig_unscaled_tau"):
        out["active"][arm] = {}

    gallery_blob = None

    for s in seeds:
        # 1. Passive gnn_amortized
        t0 = time.perf_counter()
        q1 = predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0]])
        th_a, w_a, ess_a = infer_world_gnn_amortized(base, q1, cfg, seed=rec["seed"] + 100 + s, prior_cfg=prior_cfg)
        ro_a = rollout_world_posterior(base, menu, th_a, w_a, m_keep)
        out["passive"]["gnn_amortized"][s] = _summarize_arm(
            "gnn_amortized", th_a, w_a, ess_a, ro_a, eval_idx, touched_base, q_conf["gnn_amortized"][s], (time.perf_counter() - t0) * 1000.0
        )

        # 2. Passive gnn_smc
        t0 = time.perf_counter()
        th_g, w_g, ess_g, _ = infer_world_gnn_smc(
            base, obs_list, q1, cfg, taus["gnn_smc"], seed=rec["seed"] + 200 + s, prior_cfg=prior_cfg
        )
        ro_g = rollout_world_posterior(base, menu, th_g, w_g, m_keep)
        out["passive"]["gnn_smc"][s] = _summarize_arm(
            "gnn_smc", th_g, w_g, ess_g, ro_g, eval_idx, touched_base, q_conf["gnn_smc"][s], (time.perf_counter() - t0) * 1000.0
        )

        # 3. Active random_probe (same 2-drop GNN + sqrt(2) SMC, only probe selection is random!)
        t0 = time.perf_counter()
        rng_r = np.random.default_rng(rec["seed"] + 300 + s * 31)
        r_idx = int(rng_r.choice([i for i in range(1, len(menu)) if i not in eval_idx]))
        r_edit = menu[r_idx]
        obs_r = rec["probe_obs"][r_idx]
        drop_r = encode_world_drop(base, r_edit, obs_r["obs_xy"], prior_cfg)
        q2_r = predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0], drop_r])
        obs_pair_r = [(menu[0], obs0["obs_xy"]), (r_edit, obs_r["obs_xy"])]
        th_rp, w_rp, ess_rp, _ = infer_world_gnn_smc(
            base, obs_pair_r, q2_r, cfg, taus["gnn_smc"], seed=rec["seed"] + 500 + s, prior_cfg=prior_cfg, scale_by_sqrt_m=True
        )
        ro_rp = rollout_world_posterior(base, menu, th_rp, w_rp, m_keep)
        held_r = [i for i in eval_idx if i != r_idx]
        touched_r = touched_base | {b for b in obs_r["touched_bodies"] if b >= 1}
        res_rp = _summarize_arm(
            "random_probe", th_rp, w_rp, ess_rp, ro_rp, held_r, touched_r, None, (time.perf_counter() - t0) * 1000.0
        )
        res_rp["new_targets_discovered"] = len(touched_r - touched_base)
        res_rp["probe_kind"] = r_edit.kind
        out["active"]["random_probe"][s] = res_rp

        # 4. Active gnn_eig_probe (multi-DOF EIG + 2-drop pooled GNN + sqrt(2)-tempered SMC!)
        t0 = time.perf_counter()
        e_idx, e_edit, eig_scores = select_multidof_eig_probe(ro_g, menu, set(eval_idx))
        obs_e = rec["probe_obs"][e_idx]
        drop_e = encode_world_drop(base, e_edit, obs_e["obs_xy"], prior_cfg)
        q2_e = predict_world_posterior(_WORKER_MODELS[s], [rec["drops"][0], drop_e])
        obs_pair_e = [(menu[0], obs0["obs_xy"]), (e_edit, obs_e["obs_xy"])]
        th_eg, w_eg, ess_eg, _ = infer_world_gnn_smc(
            base, obs_pair_e, q2_e, cfg, taus["gnn_smc"], seed=rec["seed"] + 500 + s, prior_cfg=prior_cfg, scale_by_sqrt_m=True
        )
        ro_eg = rollout_world_posterior(base, menu, th_eg, w_eg, m_keep)
        held_e = [i for i in eval_idx if i != e_idx]
        touched_e = touched_base | {b for b in obs_e["touched_bodies"] if b >= 1}
        res_eg = _summarize_arm(
            "gnn_eig_probe", th_eg, w_eg, ess_eg, ro_eg, held_e, touched_e, q_conf["gnn_eig_probe"][s], (time.perf_counter() - t0) * 1000.0
        )
        res_eg["new_targets_discovered"] = len(touched_e - touched_base)
        res_eg["probe_kind"] = e_edit.kind
        res_eg["probe_idx"] = e_idx
        out["active"]["gnn_eig_probe"][s] = res_eg

        # 5. Phase 3A Ablation: gnn_eig_unscaled_tau (same probe & 2-drop GNN, NO sqrt(M) scaling!)
        t0 = time.perf_counter()
        th_eu, w_eu, ess_eu, _ = infer_world_gnn_smc(
            base, obs_pair_e, q2_e, cfg, taus["gnn_smc"], seed=rec["seed"] + 500 + s, prior_cfg=prior_cfg, scale_by_sqrt_m=False
        )
        ro_eu = rollout_world_posterior(base, menu, th_eu, w_eu, m_keep)
        res_eu = _summarize_arm(
            "gnn_eig_unscaled_tau", th_eu, w_eu, ess_eu, ro_eu, held_e, touched_e, None, (time.perf_counter() - t0) * 1000.0
        )
        out["active"]["gnn_eig_unscaled_tau"][s] = res_eu

        # Capture rich gallery record for seed 0 on OOD N=4 / N=5 showcase parents!
        if capture_gallery and s == seeds[0]:
            passive_mean = (th_g * w_g[:, None]).sum(axis=0)
            active_mean = (th_eg * w_eg[:, None]).sum(axis=0)
            # Pick a held-out edit where active beat passive cleanly for visual comparison
            per_edit_gain = []
            for hi in held_e:
                ep = float(np.sqrt(np.mean(np.sum((ro_g["mean_path"][hi] - gt[hi]) ** 2, axis=-1))) * 1000.0)
                ea = float(np.sqrt(np.mean(np.sum((ro_eg["mean_path"][hi] - gt[hi]) ** 2, axis=-1))) * 1000.0)
                per_edit_gain.append((ep - ea, hi, ep, ea))
            per_edit_gain.sort(reverse=True)
            _, best_eval_i, passive_eval_mm, active_eval_mm = per_edit_gain[0]

            gallery_blob = {
                "seed": rec["seed"],
                "n_bodies": n,
                "direction": float(base.direction),
                "bumpers": [{"id": b.id, "pos": list(b.position), "r": float(b.radius)} for b in base.bumpers],
                "segments": [{"id": sg.id, "a": list(sg.a), "b": list(sg.b), "r": float(sg.radius)} for sg in base.segments],
                "radii": [float(b.radius) for b in base.bodies],
                "true_vec": true_vec.tolist(),
                "passive_mean_vec": passive_mean.tolist(),
                "active_mean_vec": active_mean.tolist(),
                "probe_idx": e_idx,
                "probe_label": e_edit.label,
                "probe_kind": e_edit.kind,
                "eval_idx": best_eval_i,
                "eval_label": menu[best_eval_i].label,
                "eig_scores": [float(v) for v in eig_scores],
                "menu_labels": [m.label for m in menu],
                "menu_kinds": [m.kind for m in menu],
                "touched_base": sorted(touched_base),
                "touched_after_probe": sorted(touched_e),
                "passive_rmse_mm": out["passive"]["gnn_smc"][s]["all_rmse_mm"],
                "active_rmse_mm": res_eg["all_rmse_mm"],
                "prior_smc_rmse_mm": out["passive"]["prior_smc"]["all_rmse_mm"],
                "passive_eval_mm": passive_eval_mm,
                "active_eval_mm": active_eval_mm,
                # Subsample trajectories every 2 frames (61 pts) to keep JSON compact & crisp
                "base_obs_xy": obs0["obs_xy"][::2].tolist(),
                "base_gt_xy": gt[0][::2].tolist(),
                "probe_obs_xy": obs_e["obs_xy"][::2].tolist(),
                "probe_gt_xy": gt[e_idx][::2].tolist(),
                "eval_gt_xy": gt[best_eval_i][::2].tolist(),
                "eval_passive_xy": ro_g["mean_path"][best_eval_i][::2].tolist(),
                "eval_active_xy": ro_eg["mean_path"][best_eval_i][::2].tolist(),
                "eval_prior_smc_xy": ro_ps["mean_path"][best_eval_i][::2].tolist(),
            }

    out["gallery"] = gallery_blob
    return out


def _run_engine_audit(test_records: list[dict], per_n: int = 4) -> dict:
    """Two-rate (1920 & 3840 Hz) parity & latency audit of the generalized N-body adaptive engine vs Pymunk."""
    audit = {}
    for n in sorted({r["n_bodies"] for r in test_records}):
        subset = [r for r in test_records if r["n_bodies"] == n][:per_n]
        rmses_1920, rmses_3840 = [], []
        t_pm_1920, t_ad_1920, t_pm_3840, t_ad_3840 = [], [], [], []
        mismatches_1920, mismatches_3840 = 0, 0
        total_cases = 0

        for r in subset:
            base = r["base_world"]
            menu = r["menu"]
            tp = r["true_params"]
            for e_idx in (0, 2, 7, 13):
                w = apply_world_params(apply_intervention(base, menu[e_idx]), tp)
                total_cases += 1

                # 1920 Hz
                t0 = time.perf_counter()
                p_pm, fp_pm = simulate_pymunk(w, hz=1920)
                t_pm_1920.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                p_ad, fp_ad, _ = simulate_adaptive(w, hz=1920)
                t_ad_1920.append((time.perf_counter() - t0) * 1000.0)
                rmses_1920.append(float(np.sqrt(np.mean(np.sum((p_pm - p_ad) ** 2, axis=-1))) * 1000.0))
                if set(fp_pm.keys()) != set(fp_ad.keys()):
                    mismatches_1920 += 1

                # 3840 Hz (base + one edit to keep audit brisk)
                if e_idx in (0, 2):
                    t0 = time.perf_counter()
                    p_pm3, fp_pm3 = simulate_pymunk(w, hz=3840)
                    t_pm_3840.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter()
                    p_ad3, fp_ad3, _ = simulate_adaptive(w, hz=3840)
                    t_ad_3840.append((time.perf_counter() - t0) * 1000.0)
                    rmses_3840.append(float(np.sqrt(np.mean(np.sum((p_pm3 - p_ad3) ** 2, axis=-1))) * 1000.0))
                    if set(fp_pm3.keys()) != set(fp_ad3.keys()):
                        mismatches_3840 += 1

        audit[str(n)] = {
            "cases_1920": total_cases,
            "med_rmse_1920_mm": float(np.median(rmses_1920)),
            "p95_rmse_1920_mm": float(np.percentile(rmses_1920, 95)),
            "mismatches_1920": mismatches_1920,
            "pymunk_1920_ms": float(np.median(t_pm_1920)),
            "adaptive_1920_ms": float(np.median(t_ad_1920)),
            "med_rmse_3840_mm": float(np.median(rmses_3840)),
            "p95_rmse_3840_mm": float(np.percentile(rmses_3840, 95)),
            "mismatches_3840": mismatches_3840,
            "pymunk_3840_ms": float(np.median(t_pm_3840)),
            "adaptive_3840_ms": float(np.median(t_ad_3840)),
        }
    return audit


def _select_tau(val_results: list[dict], arm: str, tau_grid: list[float], ess_min: float) -> tuple[float, dict]:
    """Select tau strictly on val (N in {2, 3}): lowest mean RMSE among tau with median ESS >= ess_min."""
    table = {}
    feasible = []
    for tau in tau_grid:
        rmses = [r[arm][tau][0] for r in val_results]
        esses = [r[arm][tau][1] for r in val_results]
        mean_r = float(np.mean(rmses))
        med_e = float(np.median(esses))
        table[str(tau)] = {"mean_rmse_mm": mean_r, "med_ess": med_e}
        if med_e >= ess_min:
            feasible.append((mean_r, tau))
    if feasible:
        feasible.sort()
        chosen = feasible[0][1]
    else:
        # Fallback: highest ESS tau
        chosen = max(tau_grid, key=lambda t: table[str(t)]["med_ess"])
    return float(chosen), table


def _aggregate_regime(parent_rows: list[dict], seeds: list[int]) -> dict:
    """Aggregate passive and active metrics across a parent cohort (with seed means & spreads)."""
    learned_passive = ("gnn_amortized", "gnn_smc")
    nonlearned_passive = ("prior_analytic", "map_opt", "prior_is", "prior_smc")
    learned_active = ("random_probe", "gnn_eig_probe", "gnn_eig_unscaled_tau")
    nonlearned_active = ("prior_eig_probe",)

    def _agg_dicts(dicts):
        if not dicts:
            return {}
        keys = [k for k in dicts[0].keys() if isinstance(dicts[0][k], (int, float)) or dicts[0][k] is None]
        res = {}
        for k in keys:
            vals = [d[k] for d in dicts if d.get(k) is not None]
            if not vals:
                res[k] = None
            elif k in ("ess", "conf_width_mm", "latency_ms"):
                res[k] = float(np.median(vals))
            else:
                res[k] = float(np.mean(vals))
        return res

    out = {"n_parents": len(parent_rows), "passive": {}, "active": {}}

    for arm in nonlearned_passive:
        out["passive"][arm] = _agg_dicts([r["passive"][arm] for r in parent_rows])

    for arm in learned_passive:
        per_seed = {s: _agg_dicts([r["passive"][arm][s] for r in parent_rows]) for s in seeds}
        merged = {}
        for k in per_seed[seeds[0]].keys():
            vals = [per_seed[s][k] for s in seeds if per_seed[s][k] is not None]
            merged[k] = float(np.mean(vals)) if vals else None
        merged["seed_all_rmse_mm"] = [per_seed[s]["all_rmse_mm"] for s in seeds]
        merged["seed_target_rmse_mm"] = [per_seed[s]["target_rmse_mm"] for s in seeds]
        out["passive"][arm] = merged

    for arm in nonlearned_active:
        out["active"][arm] = _agg_dicts([r["active"][arm] for r in parent_rows])

    for arm in learned_active:
        per_seed = {s: _agg_dicts([r["active"][arm][s] for r in parent_rows]) for s in seeds}
        merged = {}
        for k in per_seed[seeds[0]].keys():
            vals = [per_seed[s][k] for s in seeds if per_seed[s][k] is not None]
            merged[k] = float(np.mean(vals)) if vals else None
        merged["seed_all_rmse_mm"] = [per_seed[s]["all_rmse_mm"] for s in seeds]
        merged["seed_target_rmse_mm"] = [per_seed[s]["target_rmse_mm"] for s in seeds]
        out["active"][arm] = merged

    return out


def _parent_metric_vec(rows: list[dict], group: str, arm: str, key: str, seeds: list[int]) -> np.ndarray:
    """Return 1D per-parent array (averaging over seeds for learned arms) for paired parent bootstrap."""
    vals = []
    for r in rows:
        entry = r[group][arm]
        if isinstance(entry, dict) and seeds[0] in entry:
            vals.append(float(np.mean([entry[s][key] for s in seeds])))
        else:
            vals.append(float(entry[key]))
    return np.asarray(vals, dtype=float)


def _compute_contrasts(rows: list[dict], seeds: list[int], n_boot: int) -> dict:
    """Paired parent bootstrap 95% CIs across headline passive, active, and Phase 3A tempering contrasts."""
    specs = [
        ("gnn_smc_vs_prior_analytic", ("passive", "gnn_smc"), ("passive", "prior_analytic"), "all_rmse_mm"),
        ("gnn_smc_vs_map_opt", ("passive", "gnn_smc"), ("passive", "map_opt"), "all_rmse_mm"),
        ("gnn_smc_vs_prior_is", ("passive", "gnn_smc"), ("passive", "prior_is"), "all_rmse_mm"),
        ("gnn_smc_vs_prior_smc", ("passive", "gnn_smc"), ("passive", "prior_smc"), "all_rmse_mm"),
        ("gnn_smc_vs_gnn_amortized", ("passive", "gnn_smc"), ("passive", "gnn_amortized"), "all_rmse_mm"),
        ("gnn_amortized_vs_prior_smc", ("passive", "gnn_amortized"), ("passive", "prior_smc"), "all_rmse_mm"),
        ("gnn_eig_vs_passive_gnn_smc", ("active", "gnn_eig_probe"), ("passive", "gnn_smc"), "all_rmse_mm"),
        ("gnn_eig_vs_random_probe", ("active", "gnn_eig_probe"), ("active", "random_probe"), "all_rmse_mm"),
        ("gnn_eig_vs_prior_eig", ("active", "gnn_eig_probe"), ("active", "prior_eig_probe"), "all_rmse_mm"),
        ("sqrt_m_ess_gain", ("active", "gnn_eig_probe"), ("active", "gnn_eig_unscaled_tau"), "ess"),
    ]
    out = {}
    for i, (name, (ga, aa), (gb, ab), key) in enumerate(specs):
        va = _parent_metric_vec(rows, ga, aa, key, seeds)
        vb = _parent_metric_vec(rows, gb, ab, key, seeds)
        out[name] = bootstrap_estimate(va - vb, seed=9000 + i, draws=n_boot)
    return out


def run_study(config_path: Path, output_dir: Path, workers: int | None = None, reuse_checkpoints: bool = False):
    t_start = time.perf_counter()
    cfg = json.loads(config_path.read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    n_workers = workers if workers is not None else min(10, max(1, (os.cpu_count() or 4) - 2))
    if (output_dir / "results.json").exists():
        raise FileExistsError(f"Completed report already exists in {output_dir}")
    if not reuse_checkpoints and any(output_dir.glob("seed-*/entity_abducer.pt")):
        raise FileExistsError(f"Frozen checkpoints exist in {output_dir}; use --reuse-checkpoints or a fresh directory")
    if not cfg["scoring_indices"] or len(set(cfg["scoring_indices"])) != len(cfg["scoring_indices"]) or not set(cfg["scoring_indices"]) < set(range(1, 15)):
        raise ValueError("Reserve distinct scoring and probe edits")
    seeds = [int(s) for s in cfg["gnn_seeds"]]

    print(f"[Phase 3] Starting structural generalization study ({n_workers} workers, reuse_checkpoints={reuse_checkpoints})...")

    # --- 1. Generate all disjoint parent cohorts in parallel ---
    tasks = []
    split_specs = [
        ("fit_per_n", "fit"),
        ("val_per_n", "val"),
        ("cal_per_n", "cal"),
        ("test_per_n", "test"),
    ]
    for split_key, split_name in split_specs:
        base_seed = int(cfg["seed_offsets"][split_name])
        offset = 0
        for n_str, count in cfg["splits"][split_key].items():
            n_b = int(n_str)
            for _ in range(int(count)):
                tasks.append((base_seed + offset, n_b, split_name, cfg))
                offset += 1

    if len({pid for pid, *_ in tasks}) != len(tasks):
        raise ValueError("Parent seed ranges overlap")
    if reuse_checkpoints:
        tasks = [t for t in tasks if t[2] != "fit"]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        all_records = list(pool.map(_build_parent_record, tasks))
    print(f"[Phase 3] Generated {len(all_records)} disjoint N-body parents in {time.perf_counter() - t0:.1f}s")

    fit_recs = [r for r in all_records if r["split"] == "fit"]
    val_recs = [r for r in all_records if r["split"] == "val"]
    cal_recs = [r for r in all_records if r["split"] == "cal"]
    test_recs = [r for r in all_records if r["split"] == "test"]

    # --- 2. Two-rate forward engine audit across N = 2, 3, 4, 5 ---
    t0 = time.perf_counter()
    engine_audit = _run_engine_audit(test_recs, per_n=int(cfg.get("verify_3840_per_n", 4)))
    print(f"[Phase 3] Engine two-rate audit done in {time.perf_counter() - t0:.1f}s")
    for n_s, row in engine_audit.items():
        print(
            f"  N={n_s}: 1920Hz med={row['med_rmse_1920_mm']:.3f}mm (miss={row['mismatches_1920']}) "
            f"adp={row['adaptive_1920_ms']:.2f}ms vs pm={row['pymunk_1920_ms']:.2f}ms | "
            f"3840Hz med={row['med_rmse_3840_mm']:.3f}mm"
        )

    # --- 3. Train (or load) 3 Entity-Event Graph Abducer seeds STRICTLY trained on N in {2, 3} ---
    model_states = {}
    train_summary = {}
    if reuse_checkpoints:
        saved = json.loads((output_dir / "training.json").read_text())
        if saved["config"] != cfg:
            raise ValueError("Checkpoint training protocol differs from the requested run")
        train_summary = saved["training"]
        for s in seeds:
            ckpt = output_dir / f"seed-{s}" / "entity_abducer.pt"
            model_states[s] = {k: v.numpy() for k, v in torch.load(ckpt, weights_only=True).items()}
        print(f"[Phase 3] Loaded {len(seeds)} frozen Entity-Event Graph checkpoints from {output_dir}")
    else:
        fit_light = [{"n_bodies": r["n_bodies"], "drops": r["drops"], "true_vec": r["true_vec"]} for r in fit_recs]
        val_light = [{"n_bodies": r["n_bodies"], "drops": r["drops"], "true_vec": r["true_vec"]} for r in val_recs]

        t0 = time.perf_counter()
        train_tasks = [(s, fit_light, val_light, cfg) for s in seeds]
        with ProcessPoolExecutor(max_workers=min(len(seeds), n_workers)) as pool:
            trained = list(pool.map(_train_seed_worker, train_tasks))
        for s, state, best_val, val_hist, dt in trained:
            model_states[s] = state
            train_summary[str(s)] = {"best_val_nll": best_val, "train_seconds": dt, "val_history": val_hist}
            ckpt_dir = output_dir / f"seed-{s}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({k: torch.from_numpy(v) for k,v in state.items()}, ckpt_dir / "entity_abducer.pt")
            print(f"  Seed {s}: best val NLL = {best_val:.4f} ({dt:.1f}s)")
        print(f"[Phase 3] Trained {len(seeds)} Entity-Event Graph seeds in {time.perf_counter() - t0:.1f}s")

        (output_dir / "training.json").write_text(json.dumps({"config": cfg, "training": train_summary}))

    # --- 4. Calibrate tau_1 strictly on val (N in {2, 3}) ---
    t0 = time.perf_counter()
    tau_grid = [float(t) for t in cfg["tau_grid"]]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_eval_worker, initargs=(model_states, cfg)) as pool:
        val_tau_rows = list(pool.map(_eval_tau_worker, [(r, tau_grid, seeds) for r in val_recs]))

    taus = {}
    tau_tables = {}
    for arm in ("prior_is", "prior_smc", "gnn_smc"):
        taus[arm], tau_tables[arm] = _select_tau(val_tau_rows, arm, tau_grid, float(cfg["target_ess_min"]))
        print(f"  Calibrated tau_1[{arm}] = {taus[arm]:.4f} m (val ESS={tau_tables[arm][str(taus[arm])]['med_ess']:.2f}, RMSE={tau_tables[arm][str(taus[arm])]['mean_rmse_mm']:.1f} mm)")
    print(f"[Phase 3] Tau calibration done in {time.perf_counter() - t0:.1f}s")

    # --- 5. Calibrate whole-parent simultaneous conformal quantiles strictly on ID cal (N in {2, 3}) ---
    t0 = time.perf_counter()
    alpha = float(cfg["conformal_alpha"])
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_eval_worker, initargs=(model_states, cfg)) as pool:
        cal_rows = list(pool.map(_eval_cal_worker, [(r, taus, seeds) for r in cal_recs]))

    q_conf = {}
    for arm in ("prior_analytic", "prior_is", "prior_smc"):
        q_val, _ = calibrate_conformal(np.array([r[arm] for r in cal_rows]), alpha)
        q_conf[arm] = float(q_val)
    for arm in ("gnn_amortized", "gnn_smc", "gnn_eig_probe"):
        q_conf[arm] = {}
        for s in seeds:
            q_val, _ = calibrate_conformal(np.array([r[arm][s] for r in cal_rows]), alpha)
            q_conf[arm][s] = float(q_val)
    print(f"[Phase 3] Conformal calibration (ID n_cal={len(cal_recs)}) done in {time.perf_counter() - t0:.1f}s")

    # --- 6. Evaluate all 128 fresh test parents (N = 2, 3, 4, 5) in parallel ---
    t0 = time.perf_counter()
    # Capture gallery traces on all OOD N=4 and N=5 parents (first 12 of each) so we pick the cleanest showcase
    test_tasks = []
    counts = sorted({r["n_bodies"] for r in test_recs})
    seen_per_n = dict.fromkeys(counts, 0)
    for r in test_recs:
        nb = r["n_bodies"]
        cap = nb in (4, 5) and seen_per_n[nb] < 12
        seen_per_n[nb] += 1
        test_tasks.append((r, taus, q_conf, seeds, cap))

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_eval_worker, initargs=(model_states, cfg)) as pool:
        test_rows = list(pool.map(_eval_test_parent_worker, test_tasks))
    print(f"[Phase 3] Evaluated {len(test_rows)} test parents (N={counts}) in {time.perf_counter() - t0:.1f}s")

    # --- 7. Aggregate by N, by ID (2..3) vs Zero-Shot OOD (4..5), and paired bootstrap CIs ---
    by_n = {}
    for n in counts:
        sub = [r for r in test_rows if r["n_bodies"] == n]
        by_n[str(n)] = _aggregate_regime(sub, seeds)

    id_rows = [r for r in test_rows if r["n_bodies"] in (2, 3)]
    ood_rows = [r for r in test_rows if r["n_bodies"] >= 4]
    ood_key = f"zero_shot_ood_4_{counts[-1]}"
    all_key = f"all_2_to_{counts[-1]}"
    regimes = {
        "in_dist_2_3": _aggregate_regime(id_rows, seeds),
        ood_key: _aggregate_regime(ood_rows, seeds),
        all_key: _aggregate_regime(test_rows, seeds),
    }

    n_boot = int(cfg["bootstrap_draws"])
    contrasts = {
        "in_dist_2_3": _compute_contrasts(id_rows, seeds, n_boot),
        ood_key: _compute_contrasts(ood_rows, seeds, n_boot),
        all_key: _compute_contrasts(test_rows, seeds, n_boot),
    }

    # Select top 2 gallery showcases (best OOD N=4 and best OOD N=5 where active probe discovered new target(s) & slashed RMSE)
    galleries = {}
    for target_n in (4, 5):
        cands = [r["gallery"] for r in test_rows if r["n_bodies"] == target_n and r["gallery"] is not None]
        # Prefer cases where active probe discovered new target body(ies) AND improved unseen-edit RMSE cleanly
        cands.sort(
            key=lambda g: (
                len(set(g["touched_after_probe"]) - set(g["touched_base"])) > 0,
                g["passive_rmse_mm"] - g["active_rmse_mm"],
            ),
            reverse=True,
        )
        if cands:
            galleries[f"ood_n{target_n}"] = cands[0]

    # Evaluate explicit Phase 3 scientific gates
    ood_c = contrasts[ood_key]
    ood_agg = regimes[ood_key]
    gates = {
        "engine_exact_all_n": all(
            v["med_rmse_1920_mm"] < 0.5 and v["mismatches_1920"] == 0 for v in engine_audit.values()
        ),
        "zero_shot_gnn_smc_beats_prior_smc_ood": bool(ood_c["gnn_smc_vs_prior_smc"]["ci95"][1] < 0.0),
        "zero_shot_gnn_smc_beats_prior_is_ood": bool(ood_c["gnn_smc_vs_prior_is"]["ci95"][1] < 0.0),
        "zero_shot_active_eig_beats_passive_ood": bool(ood_c["gnn_eig_vs_passive_gnn_smc"]["ci95"][1] < 0.0),
        "zero_shot_active_eig_beats_random_ood": bool(ood_c["gnn_eig_vs_random_probe"]["ci95"][1] < 0.0),
        "sqrt_m_restores_ess_ood": bool(
            ood_agg["active"]["gnn_eig_probe"]["ess"] >= cfg["target_ess_min"]
            and ood_c["sqrt_m_ess_gain"]["ci95"][0] > 0.0
        ),
    }

    # Per-parent compact rows for downstream figure plots (CDFs, paired scatters)
    compact_parents = []
    for r in test_rows:
        compact_parents.append(
            {
                "seed": r["seed"],
                "n_bodies": r["n_bodies"],
                "prior_analytic_mm": r["passive"]["prior_analytic"]["all_rmse_mm"],
                "map_opt_mm": r["passive"]["map_opt"]["all_rmse_mm"],
                "prior_is_mm": r["passive"]["prior_is"]["all_rmse_mm"],
                "prior_smc_mm": r["passive"]["prior_smc"]["all_rmse_mm"],
                "gnn_amortized_mm": float(np.mean([r["passive"]["gnn_amortized"][s]["all_rmse_mm"] for s in seeds])),
                "gnn_smc_mm": float(np.mean([r["passive"]["gnn_smc"][s]["all_rmse_mm"] for s in seeds])),
                "prior_eig_mm": r["active"]["prior_eig_probe"]["all_rmse_mm"],
                "random_probe_mm": float(np.mean([r["active"]["random_probe"][s]["all_rmse_mm"] for s in seeds])),
                "gnn_eig_mm": float(np.mean([r["active"]["gnn_eig_probe"][s]["all_rmse_mm"] for s in seeds])),
                "gnn_eig_ess": float(np.mean([r["active"]["gnn_eig_probe"][s]["ess"] for s in seeds])),
                "gnn_unscaled_ess": float(np.mean([r["active"]["gnn_eig_unscaled_tau"][s]["ess"] for s in seeds])),
            }
        )

    results = {
        "protocol": cfg["protocol"],
        "config": cfg,
        "runtime_seconds": float(time.perf_counter() - t_start),
        "engine_audit": engine_audit,
        "training": train_summary,
        "calibrated_taus": taus,
        "tau_tables": tau_tables,
        "conformal_quantiles_id": {
            k: (v if isinstance(v, float) else {str(s): val for s, val in v.items()})
            for k, v in q_conf.items()
        },
        "by_n": by_n,
        "regimes": regimes,
        "contrasts": contrasts,
        "gates": gates,
        "galleries": galleries,
        "parents": compact_parents,
    }

    (output_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (output_dir / "report-kind.json").write_text(json.dumps({"kind": cfg["protocol"]}, indent=2) + "\n")

    # Print crisp executive summary
    print("\n================ PHASE 3 STRUCTURAL GENERALIZATION SUMMARY ================")
    for reg_name in ("in_dist_2_3", ood_key):
        reg = regimes[reg_name]
        print(f"\n--- {reg_name} ({reg['n_parents']} parents) ---")
        for arm in ("prior_analytic", "map_opt", "prior_is", "prior_smc", "gnn_amortized", "gnn_smc"):
            d = reg["passive"][arm]
            print(
                f"  [passive] {arm:15s} | all={d['all_rmse_mm']:5.1f}mm tgt={d['target_rmse_mm']:5.1f}mm "
                f"| ESS={d['ess']:4.2f} | g={d['g_mae']:.3f} drag={d['drag_mae']:.3f} m_tch={d['mass_touched_mae']:.3f} "
                f"e={d['e_mae']:.3f} mu={d['mu_mae']:.3f}"
                + (f" | cov={d['conf_covered']*100:4.1f}% w={d['conf_width_mm']:5.0f}mm" if "conf_covered" in d else "")
            )
        for arm in ("prior_eig_probe", "random_probe", "gnn_eig_probe", "gnn_eig_unscaled_tau"):
            d = reg["active"][arm]
            print(
                f"  [active ] {arm:20s} | all={d['all_rmse_mm']:5.1f}mm tgt={d['target_rmse_mm']:5.1f}mm "
                f"| ESS={d['ess']:4.2f} | g={d['g_mae']:.3f} drag={d['drag_mae']:.3f} m_tch={d['mass_touched_mae']:.3f}"
                + (f" | cov={d['conf_covered']*100:4.1f}% w={d['conf_width_mm']:5.0f}mm" if "conf_covered" in d else "")
            )
    print(f"\n--- Zero-Shot OOD (N=4..{counts[-1]}) Paired Contrasts (95% bootstrap CI) ---")
    for k, v in ood_c.items():
        print(f"  {k:30s}: {v['mean']:+7.2f}  CI [{v['ci95'][0]:+7.2f}, {v['ci95'][1]:+7.2f}]")
    print("\nGates:", json.dumps(gates, indent=2))
    print(f"Total runtime: {results['runtime_seconds']:.1f}s -> saved to {output_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Phase 3 Structural Generalization Study")
    parser.add_argument("--config", type=Path, default=Path("configs/structural-generalization.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/structural-generalization-v2"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--reuse-checkpoints", action="store_true")
    args = parser.parse_args()
    run_study(args.config, args.output, workers=args.workers, reuse_checkpoints=args.reuse_checkpoints)


if __name__ == "__main__":
    main()
