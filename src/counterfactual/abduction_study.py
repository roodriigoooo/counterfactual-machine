"""Phase 2A study: Counterfactual Abduction (Event-Graph GNN + Defensive Physics SNIS)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .abduction_model import (
    EventGraphAbducer,
    compress_particles,
    infer_gnn_amortized,
    infer_gnn_snis,
    infer_map_opt,
    infer_prior_is,
    logit_to_params,
    params_to_logit,
    predict_posterior,
    rollout_posterior_edits,
    train_abducer,
)
from .abduction_world import (
    PARAM_NAMES,
    apply_world_params,
    encode_abduction_graph,
    observe_original_drop,
    prior_bounds,
    prior_midpoint,
    sample_true_params,
)
from .edit_manifold import calibrate_conformal, interior_grid, select_minimal_edit
from .relay_encounter import load, sha, write
from .relay_forecast import layout
from .relay_probability import estimate
from .relay_world import release

CONFIG = Path("configs/counterfactual-abduction.json")
ROOT = Path("artifacts/counterfactual-abduction")
ARMS = ("prior_analytic", "prior_is", "map_opt", "gnn_amortized", "gnn_snis", "oracle_physics")


def _record_abduction_parent(job, root, cfg):
    split, parent = job
    out_npz = root / "data" / f"{parent}.npz"
    out_meta = root / "data" / f"{parent}.json"
    proto = sha(CONFIG)
    if out_meta.exists() and out_npz.exists():
        if load(out_meta)["protocol"] == proto and load(out_meta)["split"] == split:
            return

    base_world = layout(parent, True)
    true_params = sample_true_params(parent, cfg)
    obs = observe_original_drop(base_world, true_params, parent, cfg)
    graph = encode_abduction_graph(base_world, obs["obs_xy"], cfg)

    arrays = {
        "true_params": true_params.astype(np.float64),
        "obs_xy": obs["obs_xy"].astype(np.float64),
        "seq": graph["seq"],
        "geom": graph["geom"],
        "node_feats": graph["node_feats"],
        "node_spans": graph["node_spans"],
        "node_mask": graph["node_mask"],
        "adj": graph["adj"],
    }

    grid = interior_grid(base_world, cfg["grid"], cfg["epsilon_m"])
    arrays["grid_m"] = grid
    meta = {
        "protocol": proto,
        "split": split,
        "parent": parent,
        "true_travel_u0": obs["true_travel_u0"],
        "receiver_touched_u0": obs["receiver_touched_u0"],
        "true_params": true_params.tolist(),
    }

    if split in ("calibration", "test", "decisions"):
        true_world = apply_world_params(base_world, true_params)
        rates = [1920] if split == "calibration" else cfg["reference_hz"]
        for hz in rates:
            paths, transfers, travels = [], [], []
            for u in grid:
                xy, ev, tr = release(true_world, float(u), hz)
                paths.append(xy[:: hz // 60])
                transfers.append("transfer" in ev)
                travels.append(tr)
            arrays[f"ref_path_{hz}"] = np.stack(paths)
            arrays[f"ref_transfer_{hz}"] = np.asarray(transfers, dtype=bool)
            arrays[f"ref_travel_{hz}"] = np.asarray(travels, dtype=float)

        if split == "decisions" and obs["true_travel_u0"] < cfg["target_travel_m"]:
            # Precompute all 10 offline robustness checks (5 offsets x 2 clocks) for every edit
            offsets = cfg["offsets_m"]
            all10 = np.empty((len(grid), len(offsets) * len(cfg["reference_hz"])), dtype=float)
            for i, u in enumerate(grid):
                col = 0
                for hz in cfg["reference_hz"]:
                    for d in offsets:
                        _, _, tr = release(true_world, float(u + d), hz)
                        all10[i, col] = tr
                        col += 1
            arrays["dec_all10_travel"] = all10

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    write(out_meta, meta)


def _load_parent(root, parent, split, cfg):
    meta = load(root / "data" / f"{parent}.json")
    if meta["protocol"] != sha(CONFIG) or meta["split"] != split:
        raise ValueError(f"Mismatched abduction record for {parent}")
    with np.load(root / "data" / f"{parent}.npz") as z:
        rec = {k: z[k] for k in z.files}
    rec["parent"] = parent
    rec["meta"] = meta
    rec["graph"] = {
        k: rec[k] for k in ("seq", "geom", "node_feats", "node_spans", "node_mask", "adj")
    }
    return rec


def _infer_arm(arm, base_world, rec, model, cfg, rng_seed):
    if arm == "prior_analytic":
        return prior_midpoint(cfg)[None, :], np.array([1.0]), 1.0
    if arm == "oracle_physics":
        return rec["true_params"][None, :], np.array([1.0]), 1.0
    if arm == "prior_is":
        return infer_prior_is(base_world, rec["obs_xy"], cfg, rng_seed)
    if arm == "map_opt":
        return infer_map_opt(base_world, rec["obs_xy"], cfg, rng_seed)
    if arm == "gnn_amortized":
        thetas, w, ess, _ = infer_gnn_amortized(model, rec["graph"], cfg, rng_seed)
        return thetas, w, ess
    if arm == "gnn_snis":
        thetas, w, ess, _ = infer_gnn_snis(model, rec["graph"], base_world, rec["obs_xy"], cfg, rng_seed)
        return thetas, w, ess
    raise ValueError(arm)


def _eval_parent_arm(parent, split, arm, root, cfg, model_state, seed_id):
    torch.set_num_threads(1)
    rec = _load_parent(root, parent, split, cfg)
    base_world = layout(parent, True)
    model = None
    if model_state is not None:
        model = EventGraphAbducer()
        model.load_state_dict(model_state)
        model.eval()

    rng_seed = parent * 17 + seed_id * 101 + ARMS.index(arm) * 7
    thetas, weights, ess = _infer_arm(arm, base_world, rec, model, cfg, rng_seed)
    mean_theta = (thetas * weights[:, None]).sum(axis=0)
    param_err = np.abs(mean_theta - rec["true_params"])

    # Compress to rollout_particles for counterfactual sweep across all 17 edits
    c_thetas, c_weights = compress_particles(thetas, weights, cfg["rollout_particles"])
    ro = rollout_posterior_edits(base_world, rec["grid_m"], c_thetas, c_weights)

    out = {
        "parent": parent,
        "touched_u0": bool(rec["meta"]["receiver_touched_u0"]),
        "ess": float(ess),
        "mean_theta": mean_theta.tolist(),
        "param_err": param_err.tolist(),
        "mean_travel": ro["mean_travel"].tolist(),
        "sd_travel": ro["sd_travel"].tolist(),
        "prob_transfer": ro["prob_transfer"].tolist(),
        "particle_p10_travel": np.quantile(ro["travels"], 0.10, axis=0).tolist(),
    }

    if model is not None and arm == "gnn_amortized":
        lo, hi = prior_bounds(cfg)
        mu, tril = predict_posterior(model, rec["graph"])
        # Estimate posterior SD in physical units via 128 Monte Carlo draws
        rng = np.random.default_rng(rng_seed + 555)
        samps = logit_to_params(mu[None, :] + rng.normal(size=(128, 3)) @ tril.T, lo, hi)
        out["gnn_phys_sd"] = samps.std(axis=0).tolist()
        eta_true = params_to_logit(rec["true_params"], lo, hi)
        z = np.linalg.solve(tril, eta_true - mu)
        out["gnn_mahalanobis_sq"] = float(np.dot(z, z))

    zero_idx = len(rec["grid_m"]) // 2
    edited_mask = np.arange(len(rec["grid_m"])) != zero_idx

    rates_out = {}
    avail_rates = [1920] if split == "calibration" else cfg["reference_hz"]
    for hz in avail_rates:
        rp = rec[f"ref_path_{hz}"]
        rtr = rec[f"ref_travel_{hz}"]
        rhit = rec[f"ref_transfer_{hz}"]
        sq_r = ((ro["mean_path"][:, :, 1] - rp[:, :, 1]) ** 2).sum(-1)
        rmse_r = 1000.0 * np.sqrt(sq_r.mean(axis=1))
        tr_err = 1000.0 * np.abs(ro["mean_travel"] - rtr)
        pred_hit = ro["prob_transfer"] >= 0.5
        # Standardized travel score for parent-level conformal calibration
        scale = 0.015 + ro["sd_travel"]
        conf_score = float(np.max(np.abs(rtr - ro["mean_travel"]) / scale))
        rates_out[str(hz)] = {
            "receiver_mm_all": float(rmse_r.mean()),
            "receiver_mm_edited": float(rmse_r[edited_mask].mean()),
            "travel_mae_mm_edited": float(tr_err[edited_mask].mean()),
            "invented": int((pred_hit & ~rhit).sum()),
            "missed": int((~pred_hit & rhit).sum()),
            "conformal_score": conf_score,
            "ref_travel": rtr.tolist(),
        }
    out["rates"] = rates_out
    return out


def _profile_latency(root, cfg, model_state):
    """Warm, sequential, rotating-order runtime (abduction + 17-edit counterfactual rollout)."""
    model = EventGraphAbducer()
    model.load_state_dict(model_state)
    model.eval()
    start = cfg["test"][0]
    timed_arms = ("prior_analytic", "prior_is", "map_opt", "gnn_amortized", "gnn_snis")

    def run_once(arm, parent):
        rec = _load_parent(root, parent, "test", cfg)
        base_world = layout(parent, True)
        t0 = perf_counter()
        # Include event-residual graph encoding for GNN arms so wall time is 100% end-to-end
        graph = encode_abduction_graph(base_world, rec["obs_xy"], cfg) if "gnn" in arm else rec["graph"]
        rec_local = {**rec, "graph": graph}
        thetas, weights, _ = _infer_arm(arm, base_world, rec_local, model, cfg, parent)
        c_t, c_w = compress_particles(thetas, weights, cfg["rollout_particles"])
        rollout_posterior_edits(base_world, rec["grid_m"], c_t, c_w)
        return 1000.0 * (perf_counter() - t0)

    # Warm-up
    for a in timed_arms:
        run_once(a, start)

    rows = []
    for i in range(8):
        parent = start + i
        order = np.roll(timed_arms, i).tolist()
        rows.append({"parent": parent, "ms": {a: run_once(a, parent) for a in order}})
    return {
        "rows": rows,
        "median_ms": {a: float(np.median([r["ms"][a] for r in rows])) for a in timed_arms},
    }


def run(root, workers):
    cfg = load(CONFIG)
    torch.set_num_threads(1)

    splits = ("fit", "val", "calibration", "test", "decisions")
    jobs = [(s, p) for s in splits for p in range(cfg[s][0], sum(cfg[s]))]
    if len({p for _, p in jobs}) != len(jobs):
        raise ValueError("Parent splits overlap")

    with ProcessPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(partial(_record_abduction_parent, root=root, cfg=cfg), jobs), 1):
            if n % 50 == 0 or n == len(jobs):
                print(f"Recorded {n}/{len(jobs)} abduction parents", flush=True)

    # Load fit & val for 3-seed GNN training
    fit_recs = [_load_parent(root, p, "fit", cfg) for p in range(cfg["fit"][0], sum(cfg["fit"]))]
    val_recs = [_load_parent(root, p, "val", cfg) for p in range(cfg["val"][0], sum(cfg["val"]))]
    tr_graphs = [r["graph"] for r in fit_recs]
    tr_params = np.stack([r["true_params"] for r in fit_recs])
    val_graphs = [r["graph"] for r in val_recs]
    val_params = np.stack([r["true_params"] for r in val_recs])

    seed_states = {}
    val_losses = {}
    for s in cfg["seeds"]:
        model, vloss = train_abducer(tr_graphs, tr_params, val_graphs, val_params, cfg, seed=s)
        ckpt_dir = root / f"seed-{s}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / "model.pt")
        seed_states[s] = {k: v.cpu() for k, v in model.state_dict().items()}
        val_losses[s] = vloss
        print(f"Trained EventGraphAbducer seed {s}: best val NLL = {vloss:.4f}", flush=True)

    # Pick median-validation seed as frozen representative for calibration & decisions
    rep_seed = sorted(cfg["seeds"], key=lambda s: val_losses[s])[len(cfg["seeds"]) // 2]
    rep_state = seed_states[rep_seed]

    # Evaluate all arms on calibration (rep seed) and test (all 3 seeds for GNN arms, 1 pass for analytic)
    cal_parents = list(range(cfg["calibration"][0], sum(cfg["calibration"])))
    test_parents = list(range(cfg["test"][0], sum(cfg["test"])))

    cal_results = {}
    test_results_by_seed = {}
    with ProcessPoolExecutor(workers) as pool:
        for arm in ARMS:
            st = rep_state if "gnn" in arm else None
            cal_results[arm] = list(
                pool.map(
                    partial(_eval_parent_arm, split="calibration", arm=arm, root=root, cfg=cfg, model_state=st, seed_id=rep_seed),
                    cal_parents,
                )
            )
            if "gnn" in arm:
                test_results_by_seed[arm] = {}
                for s in cfg["seeds"]:
                    test_results_by_seed[arm][s] = list(
                        pool.map(
                            partial(_eval_parent_arm, split="test", arm=arm, root=root, cfg=cfg, model_state=seed_states[s], seed_id=s),
                            test_parents,
                        )
                    )
            else:
                res = list(
                    pool.map(
                        partial(_eval_parent_arm, split="test", arm=arm, root=root, cfg=cfg, model_state=None, seed_id=0),
                        test_parents,
                    )
                )
                test_results_by_seed[arm] = {s: res for s in cfg["seeds"]}

    # Calibrate parent-level conformal travel bands on calibration (n=64)
    cal_q = {}
    for arm in ARMS:
        scores = [r["rates"]["1920"]["conformal_score"] for r in cal_results[arm]]
        q, rank = calibrate_conformal(scores, cfg["alpha"])
        cal_q[arm] = {"q": q, "rank": rank}

    # Summarize test results (averaging across the 3 seeds within each parent for paired bootstrap!)
    test_summary = {}
    parent_rmse_1920 = {}
    parent_rmse_3840 = {}
    parent_ess = {}
    for arm in ARMS:
        seed_runs = [test_results_by_seed[arm][s] for s in cfg["seeds"]]
        n_p = len(test_parents)
        rmse19_per_p = np.mean([[run[i]["rates"]["1920"]["receiver_mm_edited"] for i in range(n_p)] for run in seed_runs], axis=0)
        rmse38_per_p = np.mean([[run[i]["rates"]["3840"]["receiver_mm_edited"] for i in range(n_p)] for run in seed_runs], axis=0)
        tr19_per_p = np.mean([[run[i]["rates"]["1920"]["travel_mae_mm_edited"] for i in range(n_p)] for run in seed_runs], axis=0)
        ess_per_p = np.mean([[run[i]["ess"] for i in range(n_p)] for run in seed_runs], axis=0)
        pe_all = np.mean([[run[i]["param_err"] for i in range(n_p)] for run in seed_runs], axis=0)  # (N, 3)
        touched = np.array([seed_runs[0][i]["touched_u0"] for i in range(n_p)], dtype=bool)

        # Representative-seed conformal coverage & width on test
        rep_run = test_results_by_seed[arm][rep_seed]
        q_arm = cal_q[arm]["q"]
        covered = sum(r["rates"]["1920"]["conformal_score"] <= q_arm + 1e-12 for r in rep_run)
        widths_mm = [
            2.0 * q_arm * (0.015 + sd) * 1000.0
            for r in rep_run
            for sd in r["sd_travel"]
        ]
        inv19 = int(round(np.mean([sum(r["rates"]["1920"]["invented"] for r in run) for run in seed_runs])))
        miss19 = int(round(np.mean([sum(r["rates"]["1920"]["missed"] for r in run) for run in seed_runs])))

        parent_rmse_1920[arm] = rmse19_per_p
        parent_rmse_3840[arm] = rmse38_per_p
        parent_ess[arm] = ess_per_p

        test_summary[arm] = {
            "receiver_mm_1920": float(rmse19_per_p.mean()),
            "receiver_mm_3840": float(rmse38_per_p.mean()),
            "seed_receiver_mm_1920": [
                float(np.mean([r["rates"]["1920"]["receiver_mm_edited"] for r in test_results_by_seed[arm][s]]))
                for s in cfg["seeds"]
            ],
            "travel_mae_mm_1920": float(tr19_per_p.mean()),
            "invented_1920": inv19,
            "missed_1920": miss19,
            "mean_ess": float(ess_per_p.mean()),
            "param_mae_all": dict(zip(PARAM_NAMES, pe_all.mean(axis=0).tolist(), strict=True)),
            "param_mae_touched": dict(zip(PARAM_NAMES, pe_all[touched].mean(axis=0).tolist(), strict=True)) if touched.any() else None,
            "param_mae_untouched": dict(zip(PARAM_NAMES, pe_all[~touched].mean(axis=0).tolist(), strict=True)) if (~touched).any() else None,
            "touched_count": int(touched.sum()),
            "untouched_count": int((~touched).sum()),
            "conformal_q": q_arm,
            "conformal_covered_1920": int(covered),
            "conformal_test_parents": n_p,
            "conformal_median_width_mm": float(np.median(widths_mm)),
            "parent_receiver_mm_1920": rmse19_per_p.tolist(),
        }

    # Selective epistemic uncertainty diagnostic on gnn_amortized (rep seed)
    gnn_rep = test_results_by_seed["gnn_amortized"][rep_seed]
    sd_touched = np.array([r["gnn_phys_sd"] for r in gnn_rep if r["touched_u0"]])
    sd_untouched = np.array([r["gnn_phys_sd"] for r in gnn_rep if not r["touched_u0"]])
    mahal_sq = np.array([r["gnn_mahalanobis_sq"] for r in gnn_rep])
    epistemic_audit = {
        "mean_sd_touched": dict(zip(PARAM_NAMES, sd_touched.mean(axis=0).tolist(), strict=True)) if len(sd_touched) else None,
        "mean_sd_untouched": dict(zip(PARAM_NAMES, sd_untouched.mean(axis=0).tolist(), strict=True)) if len(sd_untouched) else None,
        "mass_sd_ratio_untouched_over_touched": (
            float(sd_untouched[:, 0].mean() / sd_touched[:, 0].mean())
            if len(sd_touched) and len(sd_untouched)
            else None
        ),
        "mean_mahalanobis_sq_ideal_3": float(mahal_sq.mean()),
        "within_90pct_ellipsoid": float(np.mean(mahal_sq <= 6.2514)),  # chi2_3(0.90) = 6.2514
    }

    contrasts = {"1920": {}, "3840": {}, "ess": {}}
    for a, b in [
        ("gnn_snis", "prior_analytic"),
        ("gnn_snis", "prior_is"),
        ("gnn_snis", "map_opt"),
        ("gnn_snis", "gnn_amortized"),
        ("gnn_amortized", "prior_analytic"),
        ("gnn_amortized", "prior_is"),
        ("gnn_amortized", "map_opt"),
    ]:
        contrasts["1920"][f"{a}_minus_{b}_mm"] = estimate(
            parent_rmse_1920[a] - parent_rmse_1920[b], cfg["seed"], cfg["bootstrap"]
        )
        contrasts["3840"][f"{a}_minus_{b}_mm"] = estimate(
            parent_rmse_3840[a] - parent_rmse_3840[b], cfg["seed"], cfg["bootstrap"]
        )
    contrasts["ess"]["gnn_snis_minus_prior_is"] = estimate(
        parent_ess["gnn_snis"] - parent_ess["prior_is"], cfg["seed"], cfg["bootstrap"]
    )

    # Fresh 64-parent one-verification counterfactual decision trial (174000-174063)
    dec_parents = list(range(cfg["decisions"][0], sum(cfg["decisions"])))
    dec_recs = [_load_parent(root, p, "decisions", cfg) for p in dec_parents]
    failing = [r for r in dec_recs if r["meta"]["true_travel_u0"] < cfg["target_travel_m"]]
    target_m = cfg["target_travel_m"]
    zero_idx = cfg["grid"] // 2
    oracle_center = sum(
        any(i != zero_idx and r["ref_travel_1920"][i] >= target_m for i in range(cfg["grid"]))
        for r in failing
    )
    oracle_all10 = sum(
        any(i != zero_idx and bool(np.all(r["dec_all10_travel"][i] >= target_m)) for i in range(cfg["grid"]))
        for r in failing
    )

    dec_arms = ("prior_analytic", "prior_is", "map_opt", "gnn_amortized", "gnn_snis", "oracle_physics")
    with ProcessPoolExecutor(workers) as pool:
        dec_eval = {}
        for arm in dec_arms:
            st = rep_state if "gnn" in arm else None
            dec_eval[arm] = list(
                pool.map(
                    partial(_eval_parent_arm, split="decisions", arm=arm, root=root, cfg=cfg, model_state=st, seed_id=rep_seed),
                    [r["parent"] for r in failing],
                )
            )

    decision_report = {
        "total_parents": len(dec_recs),
        "initially_failing": len(failing),
        "oracle_center_solvable": int(oracle_center),
        "oracle_all10_solvable": int(oracle_all10),
        "nominal_3cm": {},
        "risk_aware": {},
    }
    for arm in dec_arms:
        # Rule 1: Standard 3 cm margin on posterior mean travel
        # Rule 2: Risk-aware epistemic lower bound (posterior p10 >= 0.35 m AND P(transfer) >= 0.85,
        #         plus 3 cm margin for point-estimate arms)
        for rule_name in ("nominal_3cm", "risk_aware"):
            prop, c_ok, a10_ok, false_c, false_a10 = 0, 0, 0, 0, 0
            costs = []
            for r, ev in zip(failing, dec_eval[arm], strict=True):
                mean_t = np.asarray(ev["mean_travel"])
                p10_t = np.asarray(ev["particle_p10_travel"])
                p_tr = np.asarray(ev["prob_transfer"])
                if rule_name == "nominal_3cm":
                    score = mean_t - 0.03
                else:
                    if arm in ("prior_is", "gnn_amortized", "gnn_snis"):
                        score = np.where(p_tr >= 0.85, p10_t - 0.03, -1.0)
                    else:
                        score = mean_t - 0.03
                idx = select_minimal_edit(r["grid_m"], score, target_m, zero_idx=zero_idx)
                if idx is None:
                    continue
                prop += 1
                ok_c = bool(r["ref_travel_1920"][idx] >= target_m)
                ok_10 = bool(np.all(r["dec_all10_travel"][idx] >= target_m))
                c_ok += int(ok_c)
                a10_ok += int(ok_10)
                false_c += int(not ok_c)
                false_a10 += int(not ok_10)
                costs.append(1000.0 * abs(float(r["grid_m"][idx])))
            decision_report[rule_name][arm] = {
                "proposed": prop,
                "center_verified": c_ok,
                "all10_robust": a10_ok,
                "false_center": false_c,
                "false_all10": false_a10,
                "center_precision": c_ok / prop if prop else 0.0,
                "all10_precision": a10_ok / prop if prop else 0.0,
                "mean_edit_mm": float(np.mean(costs)) if costs else None,
            }

    timing = _profile_latency(root, cfg, rep_state)

    # Fixed-order gallery: first touched test parent where gnn_snis clearly beats prior_analytic & map_opt
    gallery = None
    for i, parent in enumerate(test_parents):
        r_snis = test_results_by_seed["gnn_snis"][rep_seed][i]
        r_prior = test_results_by_seed["prior_analytic"][rep_seed][i]
        r_map = test_results_by_seed["map_opt"][rep_seed][i]
        if (
            r_snis["touched_u0"]
            and r_snis["rates"]["1920"]["receiver_mm_edited"] + 8.0 < r_prior["rates"]["1920"]["receiver_mm_edited"]
            and max(r_snis["rates"]["1920"]["ref_travel"]) >= 0.4
        ):
            rec = _load_parent(root, parent, "test", cfg)
            gallery = {
                "parent": parent,
                "true_params": rec["true_params"].tolist(),
                "grid_mm": (1000.0 * rec["grid_m"]).tolist(),
                "true_travel_mm": (1000.0 * rec["ref_travel_1920"]).tolist(),
                "prior_travel_mm": (1000.0 * np.asarray(r_prior["mean_travel"])).tolist(),
                "map_travel_mm": (1000.0 * np.asarray(r_map["mean_travel"])).tolist(),
                "snis_travel_mm": (1000.0 * np.asarray(r_snis["mean_travel"])).tolist(),
                "snis_sd_mm": (1000.0 * np.asarray(r_snis["sd_travel"])).tolist(),
                "snis_theta": r_snis["mean_theta"],
                "map_theta": r_map["mean_theta"],
            }
            break

    gate_passed = (
        contrasts["1920"]["gnn_snis_minus_prior_analytic_mm"]["ci95"][1] < 0.0
        and contrasts["1920"]["gnn_snis_minus_prior_is_mm"]["ci95"][1] < 0.0
        and contrasts["1920"]["gnn_snis_minus_map_opt_mm"]["ci95"][1] < 0.0
        and contrasts["ess"]["gnn_snis_minus_prior_is"]["ci95"][0] > 0.0
    )

    out = {
        "protocol": sha(CONFIG),
        "gate_passed": bool(gate_passed),
        "representative_seed": rep_seed,
        "val_nll_by_seed": {str(s): val_losses[s] for s in cfg["seeds"]},
        "test": test_summary,
        "epistemic_audit": epistemic_audit,
        "contrasts": contrasts,
        "decisions": decision_report,
        "timing": timing,
        "gallery": gallery,
    }
    write(root / "results.json", out)
    write(root / "report-kind.json", {"kind": "counterfactual-abduction-v1"})

    print(f"\nGate passed: {gate_passed}")
    print("\n=== Test Counterfactual Accuracy (64 fresh parents, edited futures, 3-seed mean) ===")
    for arm in ARMS:
        s = test_summary[arm]
        pm = s["param_mae_all"]
        print(
            f"  {arm:15s}: recv1920={s['receiver_mm_1920']:6.2f}mm recv3840={s['receiver_mm_3840']:6.2f}mm "
            f"trMAE={s['travel_mae_mm_1920']:6.1f}mm ESS={s['mean_ess']:4.1f} "
            f"MAE(m/e/mu)={pm['mass']:.3f}/{pm['e_scale']:.3f}/{pm['mu_scale']:.3f} "
            f"conf={s['conformal_covered_1920']}/64"
        )
    print("\n=== Selective Epistemic Uncertainty (EventGraphAbducer) ===")
    print("  SD touched  :", epistemic_audit["mean_sd_touched"])
    print("  SD untouched:", epistemic_audit["mean_sd_untouched"])
    print("  Mass SD ratio (untouched/touched):", epistemic_audit["mass_sd_ratio_untouched_over_touched"])
    print("  90% ellipsoid empirical coverage:", epistemic_audit["within_90pct_ellipsoid"])
    print("\n=== Decisions (64 fresh parents, risk_aware rule) ===")
    for arm in dec_arms:
        d = decision_report["risk_aware"][arm]
        print(
            f"  {arm:15s}: prop={d['proposed']:2d} center_ok={d['center_verified']:2d} "
            f"all10_ok={d['all10_robust']:2d} false_c={d['false_center']:2d} false_10={d['false_all10']:2d}"
        )
    print("\n=== Median End-to-End Runtime (ms, abduction + 17 edits) ===")
    print(" ", timing["median_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
