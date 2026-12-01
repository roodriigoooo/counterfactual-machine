"""Phase 2B (Tempered 2-Round MIS-SMC) + Phase 2C (Active 1-Probe EIG Causal Abduction) study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .abduction_model import (
    EventGraphAbducer,
    logit_to_params,
    predict_posterior,
    rollout_posterior_edits,
    train_abducer,
)
from .abduction_smc import (
    _antithetic_normal,
    infer_gnn_amortized_antithetic,
    infer_gnn_smc,
    infer_map_opt_tempered,
    infer_prior_is_tempered,
    infer_prior_smc,
    observe_probe_drop,
    rollout_with_weights,
    select_eig_probe,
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

CONFIG = Path("configs/abduction-smc-active.json")
ROOT = Path("artifacts/abduction-smc-active")

PASSIVE_ARMS = (
    "prior_analytic",
    "map_opt",
    "gnn_amortized",
    "prior_is",
    "prior_smc",
    "gnn_smc",
    "oracle_physics",
)
ACTIVE_ARMS = ("random_probe", "prior_eig_probe", "gnn_eig_probe")


def _record_parent(job, root, cfg, proto):
    split, parent = job
    out_npz = root / "data" / f"{parent}.npz"
    out_meta = root / "data" / f"{parent}.json"
    if out_meta.exists() and out_npz.exists():
        m = load(out_meta)
        if m.get("protocol") == proto and m.get("split") == split:
            return

    base_world = layout(parent, True)
    true_params = sample_true_params(parent, cfg)
    obs = observe_original_drop(base_world, true_params, parent, cfg)
    graph = encode_abduction_graph(base_world, obs["obs_xy"], cfg)
    grid = interior_grid(base_world, cfg["grid_size"], cfg["margin_m"])

    arrays = {
        "true_params": true_params.astype(np.float64),
        "obs_xy": obs["obs_xy"].astype(np.float64),
        "grid_m": grid.astype(np.float64),
        "seq": graph["seq"],
        "geom": graph["geom"],
        "node_feats": graph["node_feats"],
        "node_spans": graph["node_spans"],
        "node_mask": graph["node_mask"],
        "adj": graph["adj"],
    }

    true_world = apply_world_params(base_world, true_params)

    # Full counterfactual ground truth for val, cal, test (1920 Hz; plus 3840 Hz on test)
    if split in ("val", "cal", "test"):
        rates = (1920, 3840) if split == "test" else (1920,)
        for rate in rates:
            stride = rate // 60
            paths = []
            travels = []
            transfers = []
            for u in grid:
                xy, ev, tr = release(true_world, float(u), rate)
                paths.append(xy[::stride])
                travels.append(float(tr))
                transfers.append("transfer" in ev)
            arrays[f"paths_{rate}"] = np.asarray(paths, dtype=np.float64)
            arrays[f"travels_{rate}"] = np.asarray(travels, dtype=np.float64)
            arrays[f"transfers_{rate}"] = np.asarray(transfers, dtype=bool)

    meta = {
        "protocol": proto,
        "split": split,
        "parent": parent,
        "true_travel_u0": obs["true_travel_u0"],
        "receiver_touched_u0": obs["receiver_touched_u0"],
        "true_params": true_params.tolist(),
    }

    if split == "decisions":
        # Ground-truth initial failure & offset-checked oracle solvability
        offsets_m = [o / 1000.0 for o in cfg["offsets_mm"]]
        goal = cfg["goal_travel_m"]
        init_ok_1920 = obs["true_travel_u0"] >= goal
        _, _, tr_u0_3840 = release(true_world, 0.0, 3840)
        init_ok = init_ok_1920 and (float(tr_u0_3840) >= goal)
        meta["initially_failing"] = not init_ok
        center_ok_grid = []
        all10_ok_grid = []
        for u in grid:
            _, _, tr19 = release(true_world, float(u), 1920)
            _, _, tr38 = release(true_world, float(u), 3840)
            c_ok = (float(tr19) >= goal) and (float(tr38) >= goal)
            center_ok_grid.append(c_ok)
            if not c_ok:
                all10_ok_grid.append(False)
            else:
                ok = True
                for off in offsets_m:
                    if abs(off) < 1e-9:
                        continue
                    for r in (1920, 3840):
                        _, _, t_off = release(true_world, float(u + off), r)
                        if float(t_off) < goal:
                            ok = False
                            break
                    if not ok:
                        break
                all10_ok_grid.append(ok)
        arrays["center_ok_grid"] = np.asarray(center_ok_grid, dtype=bool)
        arrays["all10_ok_grid"] = np.asarray(all10_ok_grid, dtype=bool)
        meta["oracle_center_solvable"] = bool(any(center_ok_grid))
        meta["oracle_all10_solvable"] = bool(any(all10_ok_grid))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)
    write(out_meta, meta)


def _load_cohort(root, cfg, split):
    c = cfg["cohorts"][split]
    items = []
    for p in range(c["seed_start"], c["seed_start"] + c["count"]):
        meta = load(root / "data" / f"{p}.json")
        npz = dict(np.load(root / "data" / f"{p}.npz"))
        graph = {k: npz[k] for k in ("seq", "geom", "node_feats", "node_spans", "node_mask", "adj")}
        items.append({"parent": p, "world": layout(p, True), "meta": meta, "npz": npz, "graph": graph})
    return items


def _eval_passive_arm(arm, item, cfg, tau_map, model=None, seed_offset=0, gnn_post=None):
    w = item["world"]
    obs0 = item["npz"]["obs_xy"]
    grid = item["npz"]["grid_m"]
    p = item["parent"]
    m_keep = cfg["rollout_particles"]
    obs_list = [(0.0, obs0)]

    if arm == "prior_analytic":
        thetas = prior_midpoint(cfg)[None, :]
        weights = np.array([1.0])
        ess = 1.0
    elif arm == "oracle_physics":
        thetas = item["npz"]["true_params"][None, :]
        weights = np.array([1.0])
        ess = 1.0
    elif arm == "map_opt":
        thetas, weights, ess = infer_map_opt_tempered(w, obs_list, cfg, tau_map["map_opt"], seed=p + 100)
    elif arm == "prior_is":
        thetas, weights, ess = infer_prior_is_tempered(w, obs_list, cfg, tau_map["prior_is"], seed=p + 200)
    elif arm == "prior_smc":
        thetas, weights, ess, _ = infer_prior_smc(w, obs_list, cfg, tau_map["prior_smc"], seed=p + 300)
    elif arm == "gnn_amortized":
        if gnn_post is not None:
            mu, tril = gnn_post
            rng = np.random.default_rng(p + 400 + seed_offset)
            lo, hi = prior_bounds(cfg)
            z = _antithetic_normal(rng, m_keep, dim=3, include_mean=True)
            thetas = logit_to_params(mu[None, :] + z @ tril.T, lo, hi)
            weights = np.full(m_keep, 1.0 / m_keep, dtype=float)
            ess = float(m_keep)
        else:
            thetas, weights, ess, _ = infer_gnn_amortized_antithetic(model, item["graph"], cfg, seed=p + 400 + seed_offset)
    elif arm == "gnn_smc":
        thetas, weights, ess, _ = infer_gnn_smc(
            model,
            item["graph"],
            w,
            obs_list,
            cfg,
            tau_map["gnn_smc"],
            seed=p + 500 + seed_offset,
            prior_override=gnn_post,
        )
    else:
        raise ValueError(arm)

    ro = rollout_with_weights(w, grid, thetas, weights, m_keep)
    post_mean = (thetas * weights[:, None]).sum(axis=0)
    return {
        "thetas": thetas,
        "weights": weights,
        "ess": float(ess),
        "post_mean": post_mean,
        "rollout": ro,
    }


def _eval_active_arm(arm, item, cfg, tau_map, model=None, seed_offset=0, stage1=None, gnn_post=None):
    """Run 1 active probe drop + 2-drop tempered MIS-SMC update on item."""
    w = item["world"]
    obs0 = item["npz"]["obs_xy"]
    grid = item["npz"]["grid_m"]
    p = item["parent"]
    true_params = item["npz"]["true_params"]
    m_keep = cfg["rollout_particles"]

    if arm == "random_probe":
        rng = np.random.default_rng(p + 7000 + seed_offset)
        nz = np.where(np.abs(grid) > 1e-6)[0]
        probe_idx = int(rng.choice(nz))
        u_probe = float(grid[probe_idx])
    elif arm == "prior_eig_probe":
        s1 = stage1 if stage1 is not None else _eval_passive_arm("prior_smc", item, cfg, tau_map)
        probe_idx, u_probe, _ = select_eig_probe(s1["rollout"], grid)
    elif arm == "gnn_eig_probe":
        s1 = stage1 if stage1 is not None else _eval_passive_arm(
            "gnn_smc", item, cfg, tau_map, model=model, seed_offset=seed_offset, gnn_post=gnn_post
        )
        probe_idx, u_probe, _ = select_eig_probe(s1["rollout"], grid)
    else:
        raise ValueError(arm)

    probe = observe_probe_drop(w, true_params, u_probe, p, cfg)
    obs_both = [(0.0, obs0), (u_probe, probe["obs_xy"])]

    if arm == "prior_eig_probe":
        thetas, weights, ess, _ = infer_prior_smc(w, obs_both, cfg, tau_map["prior_smc"], seed=p + 8300)
    else:
        thetas, weights, ess, _ = infer_gnn_smc(
            model,
            item["graph"],
            w,
            obs_both,
            cfg,
            tau_map["gnn_smc"],
            seed=p + 8500 + seed_offset,
            prior_override=gnn_post,
        )

    ro = rollout_with_weights(w, grid, thetas, weights, m_keep)
    post_mean = (thetas * weights[:, None]).sum(axis=0)
    return {
        "probe_idx": probe_idx,
        "u_probe": u_probe,
        "probe_touched": bool(probe["receiver_touched"]),
        "thetas": thetas,
        "weights": weights,
        "ess": float(ess),
        "post_mean": post_mean,
        "rollout": ro,
    }


def _passive_worker(job):
    arm, item_lite, cfg, tau_map, seed_offset, gnn_post = job
    item = {
        "parent": item_lite["parent"],
        "world": layout(item_lite["parent"], True),
        "npz": item_lite["npz"],
        "graph": None,
    }
    return _eval_passive_arm(arm, item, cfg, tau_map, model=None, seed_offset=seed_offset, gnn_post=gnn_post)


def _active_worker(job):
    arm, item_lite, cfg, tau_map, seed_offset, stage1, gnn_post = job
    item = {
        "parent": item_lite["parent"],
        "world": layout(item_lite["parent"], True),
        "npz": item_lite["npz"],
        "graph": None,
    }
    return _eval_active_arm(arm, item, cfg, tau_map, model=None, seed_offset=seed_offset, stage1=stage1, gnn_post=gnn_post)


def _parent_metrics(item, res, exclude_indices=None):
    """Compute counterfactual accuracy on edited futures (excluding u=0 and any probed index)."""
    npz = item["npz"]
    grid = npz["grid_m"]
    mask = np.abs(grid) > 1e-6
    if exclude_indices:
        for idx in exclude_indices:
            mask[idx] = False

    ro = res["rollout"]
    out = {}
    for rate in (1920, 3840):
        key = f"paths_{rate}"
        if key not in npz:
            continue
        true_p = npz[key][mask]       # (E', 121, 2, 2)
        pred_p = ro["mean_path"][mask]
        recv_err = np.sqrt(((pred_p[:, :, 1] - true_p[:, :, 1]) ** 2).sum(axis=-1).mean(axis=-1))
        out[f"recv_mm_{rate}"] = float(recv_err.mean() * 1000.0)

        true_tr = npz[f"travels_{rate}"][mask]
        pred_tr = ro["mean_travel"][mask]
        out[f"travel_mae_mm_{rate}"] = float(np.abs(pred_tr - true_tr).mean() * 1000.0)

        true_tf = npz[f"transfers_{rate}"][mask]
        pred_tf = ro["prob_transfer"][mask] >= 0.5
        out[f"invented_{rate}"] = int((pred_tf & ~true_tf).sum())
        out[f"missed_{rate}"] = int((~pred_tf & true_tf).sum())

    # Parameter absolute errors
    p_err = np.abs(res["post_mean"] - npz["true_params"])
    for d, name in enumerate(PARAM_NAMES):
        out[f"mae_{name}"] = float(p_err[d])
    out["ess"] = float(res["ess"])
    out["touched_u0"] = bool(item["meta"]["receiver_touched_u0"])
    if "probe_touched" in res:
        out["probe_touched"] = bool(res["probe_touched"])
    return out


def _calibrate_taus_on_val(val_items, model0, cfg, workers=6):
    """Select tau_m strictly on val for prior_is, prior_smc, gnn_smc (never touching test!)."""
    taus = cfg["tau_grid_m"]
    min_ess = cfg["val_min_median_ess"]
    sweep = {}
    chosen = {"map_opt": 0.018}

    val_lite = [
        {"parent": it["parent"], "npz": {k: it["npz"][k] for k in ("obs_xy", "grid_m", "true_params")}}
        for it in val_items
    ]
    gnn_posts = [predict_posterior(model0, it["graph"]) for it in val_items]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for arm in ("prior_is", "prior_smc", "gnn_smc"):
            rows = []
            gps = gnn_posts if arm == "gnn_smc" else [None] * len(val_items)
            for tau in taus:
                tmap = {arm: tau}
                res_list = list(
                    ex.map(_passive_worker, [(arm, it, cfg, tmap, 0, gp) for it, gp in zip(val_lite, gps, strict=True)])
                )
                ms = [_parent_metrics(it, res) for it, res in zip(val_items, res_list, strict=True)]
                rmses = [m["recv_mm_1920"] for m in ms]
                esses = [m["ess"] for m in ms]
                rows.append({
                    "tau_m": float(tau),
                    "val_recv_mm_1920": float(np.mean(rmses)),
                    "val_median_ess": float(np.median(esses)),
                    "val_mean_ess": float(np.mean(esses)),
                })
            sweep[arm] = rows
            feasible = [r for r in rows if r["val_median_ess"] >= min_ess]
            best = min(feasible, key=lambda r: r["val_recv_mm_1920"]) if feasible else max(rows, key=lambda r: r["val_median_ess"])
            chosen[arm] = float(best["tau_m"])
            print(
                f"[val tau] {arm:10s}: chosen tau={best['tau_m']:.3f} m "
                f"(val RMSE={best['val_recv_mm_1920']:.2f} mm, med ESS={best['val_median_ess']:.2f})",
                flush=True,
            )
    return chosen, sweep


def _conformal_scores_and_widths(cal_items, cal_results, test_items, test_results, alpha, floor_m=0.02):
    """Whole-parent simultaneous conformal bands calibrated on cal (64) and evaluated on test (64)."""
    cal_scores = []
    for item, res in zip(cal_items, cal_results, strict=True):
        grid = item["npz"]["grid_m"]
        mask = np.abs(grid) > 1e-6
        y = item["npz"]["travels_1920"][mask]
        mu = res["rollout"]["mean_travel"][mask]
        sd = np.maximum(res["rollout"]["sd_travel"][mask], floor_m)
        cal_scores.append(float(np.max(np.abs(y - mu) / sd)))
    q, _ = calibrate_conformal(cal_scores, alpha)

    covered = 0
    widths_mm = []
    for item, res in zip(test_items, test_results, strict=True):
        grid = item["npz"]["grid_m"]
        mask = np.abs(grid) > 1e-6
        y = item["npz"]["travels_1920"][mask]
        mu = res["rollout"]["mean_travel"][mask]
        sd = np.maximum(res["rollout"]["sd_travel"][mask], floor_m)
        half = q * sd
        if bool(np.all(np.abs(y - mu) <= half + 1e-12)):
            covered += 1
        widths_mm.append(float(np.median(2.0 * half) * 1000.0))
    return {
        "q": float(q),
        "covered": int(covered),
        "n": len(test_items),
        "coverage": float(covered / len(test_items)),
        "median_width_mm": float(np.median(widths_mm)),
        "mean_width_mm": float(np.mean(widths_mm)),
    }


def _select_decision(ro, grid, cfg, rule):
    """Select minimal predicted-successful edit under nominal_3cm or risk_aware rule."""
    if rule == "nominal_3cm":
        ok = ro["mean_travel"] >= (cfg["goal_travel_m"] + cfg["nominal_margin_m"])
    elif rule == "risk_aware":
        # Weighted 10th percentile of posterior travel across particles
        travels = ro["travels"]   # (M, E)
        w = ro["weights"]         # (M,)
        p10 = np.empty(len(grid), dtype=float)
        for e in range(len(grid)):
            order = np.argsort(travels[:, e])
            cdf = np.cumsum(w[order])
            idx = int(np.searchsorted(cdf, 0.10))
            p10[e] = travels[order[min(idx, len(order) - 1)], e]
        ok = (p10 >= cfg["risk_p10_travel_m"]) & (ro["prob_transfer"] >= cfg["risk_min_prob"])
    else:
        raise ValueError(rule)

    # Exclude u = 0 (known failure cannot be repaired by zero edit!)
    ok = ok & (np.abs(grid) > 1e-6)
    if not np.any(ok):
        return None
    cand = np.where(ok)[0]
    best = cand[int(np.argmin(np.abs(grid[cand])))]
    return int(best)


def _eval_decisions(dec_items, arm_results_by_seed, cfg):
    failing = [i for i, it in enumerate(dec_items) if it["meta"]["initially_failing"]]
    out = {
        "total": len(dec_items),
        "initially_failing": len(failing),
        "oracle_center_solvable": sum(int(dec_items[i]["meta"]["oracle_center_solvable"]) for i in failing),
        "oracle_all10_solvable": sum(int(dec_items[i]["meta"]["oracle_all10_solvable"]) for i in failing),
    }
    for rule in ("nominal_3cm", "risk_aware"):
        out[rule] = {}
        for arm, seed_lists in arm_results_by_seed.items():
            # Average across seeds (for single-seed deterministic analytic arms, len == 1)
            props, c_oks, a10s, f_cs, shifts = [], [], [], [], []
            for res_list in seed_lists:
                prop = c_ok = a10 = f_c = 0
                sh = []
                for i in failing:
                    it = dec_items[i]
                    grid = it["npz"]["grid_m"]
                    idx = _select_decision(res_list[i]["rollout"], grid, cfg, rule)
                    if idx is None:
                        continue
                    prop += 1
                    sh.append(abs(float(grid[idx])) * 1000.0)
                    if bool(it["npz"]["center_ok_grid"][idx]):
                        c_ok += 1
                    else:
                        f_c += 1
                    if bool(it["npz"]["all10_ok_grid"][idx]):
                        a10 += 1
                props.append(prop)
                c_oks.append(c_ok)
                a10s.append(a10)
                f_cs.append(f_c)
                shifts.append(float(np.mean(sh)) if sh else 0.0)
            p_mean = float(np.mean(props))
            c_mean = float(np.mean(c_oks))
            a_mean = float(np.mean(a10s))
            out[rule][arm] = {
                "proposed": p_mean,
                "center_verified": c_mean,
                "all10_robust": a_mean,
                "false_center": float(np.mean(f_cs)),
                "center_precision": float(c_mean / p_mean) if p_mean > 0 else 0.0,
                "all10_precision": float(a_mean / p_mean) if p_mean > 0 else 0.0,
                "mean_shift_mm": float(np.mean(shifts)),
                "per_seed_center_ok": c_oks,
                "per_seed_all10": a10s,
                "per_seed_proposed": props,
            }
    return out


def _paired_contrast(a_vals, b_vals, n_boot, seed):
    diff = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    return estimate(diff, seed=seed, draws=n_boot)


def _aggregate_seed_metrics(seed_metrics_lists):
    """Aggregate per-parent metrics averaged across seeds, plus per-seed means and touched/untouched breakdown."""
    n_seeds = len(seed_metrics_lists)
    n_parents = len(seed_metrics_lists[0])

    def avg_per_parent(key):
        return [float(np.mean([seed_metrics_lists[s][i][key] for s in range(n_seeds)])) for i in range(n_parents)]

    recv19 = avg_per_parent("recv_mm_1920")
    recv38 = avg_per_parent("recv_mm_3840")
    tr19 = avg_per_parent("travel_mae_mm_1920")
    ess_pp = avg_per_parent("ess")

    touched_idx = [i for i in range(n_parents) if seed_metrics_lists[0][i]["touched_u0"]]
    untouched_idx = [i for i in range(n_parents) if not seed_metrics_lists[0][i]["touched_u0"]]

    def param_maes(indices):
        if not indices:
            return None
        return {
            name: float(np.mean([avg_per_parent(f"mae_{name}")[i] for i in indices]))
            for name in PARAM_NAMES
        }

    out = {
        "receiver_mm_1920": float(np.mean(recv19)),
        "receiver_mm_3840": float(np.mean(recv38)),
        "travel_mae_mm_1920": float(np.mean(tr19)),
        "mean_ess": float(np.mean(ess_pp)),
        "median_ess": float(np.median(ess_pp)),
        "invented_1920": float(np.mean([sum(m["invented_1920"] for m in sm) for sm in seed_metrics_lists])),
        "missed_1920": float(np.mean([sum(m["missed_1920"] for m in sm) for sm in seed_metrics_lists])),
        "param_mae": param_maes(list(range(n_parents))),
        "param_mae_touched": param_maes(touched_idx),
        "param_mae_untouched": param_maes(untouched_idx),
        "touched_count": len(touched_idx),
        "untouched_count": len(untouched_idx),
        "seed_receiver_mm_1920": [float(np.mean([m["recv_mm_1920"] for m in sm])) for sm in seed_metrics_lists],
        "seed_receiver_mm_3840": [float(np.mean([m["recv_mm_3840"] for m in sm])) for sm in seed_metrics_lists],
        "_per_parent_recv_1920": recv19,
        "_per_parent_recv_3840": recv38,
        "_per_parent_ess": ess_pp,
        "_per_parent_mass_mae": avg_per_parent("mae_mass"),
    }
    if "probe_touched" in seed_metrics_lists[0][0]:
        pt_all = avg_per_parent("probe_touched")
        pt_untouched = [pt_all[i] for i in untouched_idx]
        out["probe_touch_rate_all"] = float(np.mean(pt_all))
        out["probe_touch_rate_untouched"] = float(np.mean(pt_untouched)) if pt_untouched else 0.0
    return out


def _timing_benchmark(test_items, model0, cfg, tau_map):
    arms = ("prior_analytic", "map_opt", "gnn_amortized", "prior_is", "prior_smc", "gnn_smc")
    items = test_items[: cfg["timing_parents"]]
    times = {a: [] for a in arms}
    # Warmup
    for a in arms:
        _eval_passive_arm(a, items[0], cfg, tau_map, model=model0, seed_offset=0)
    # Rotating order over parents x repeats
    for rep in range(cfg["timing_repeats"]):
        for idx, it in enumerate(items):
            rot = (rep * len(items) + idx) % len(arms)
            order = arms[rot:] + arms[:rot]
            for a in order:
                t0 = perf_counter()
                _eval_passive_arm(a, it, cfg, tau_map, model=model0, seed_offset=0)
                times[a].append((perf_counter() - t0) * 1000.0)
    return {a: {"median_ms": float(np.median(v)), "mean_ms": float(np.mean(v))} for a, v in times.items()}


def run(config_path=CONFIG, output_root=ROOT, workers=6):
    cfg = load(config_path)
    proto = sha(config_path)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Generate all 440 fresh disjoint parents in parallel
    jobs = []
    for split, c in cfg["cohorts"].items():
        for p in range(c["seed_start"], c["seed_start"] + c["count"]):
            jobs.append((split, p))
    print(f"[data] generating/verifying {len(jobs)} fresh disjoint parents across 5 cohorts...", flush=True)
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(partial(_record_parent, root=root, cfg=cfg, proto=proto), jobs))
    print(f"[data] ready in {perf_counter() - t0:.1f}s", flush=True)

    fit_items = _load_cohort(root, cfg, "fit")
    val_items = _load_cohort(root, cfg, "val")
    cal_items = _load_cohort(root, cfg, "cal")
    test_items = _load_cohort(root, cfg, "test")
    dec_items = _load_cohort(root, cfg, "decisions")

    # 2. Train 3 independent Event-Graph GNN seeds
    fit_graphs = [it["graph"] for it in fit_items]
    fit_params = np.stack([it["npz"]["true_params"] for it in fit_items])
    val_graphs = [it["graph"] for it in val_items]
    val_params = np.stack([it["npz"]["true_params"] for it in val_items])

    models = []
    val_nlls = []
    for seed in cfg["seeds"]:
        ckpt = root / "models" / f"seed-{seed}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        model, v_nll = train_abducer(fit_graphs, fit_params, val_graphs, val_params, cfg, seed)
        torch.save(model.state_dict(), ckpt)
        models.append(model)
        val_nlls.append(float(v_nll))
        print(f"[train] seed {seed}: best val NLL = {v_nll:.4f}", flush=True)

    # 3. Calibrate likelihood temperatures strictly on val
    tau_map, tau_sweep = _calibrate_taus_on_val(val_items, models[0], cfg, workers=workers)

    # 4. Evaluate Phase 2B (7 Passive 1-Drop Arms) on cal, test, decisions (parallelized across workers!)
    print("[phase 2B] evaluating 7 passive 1-drop arms on cal, test, decisions...", flush=True)
    t_2b = perf_counter()

    def _lite(items):
        return [
            {
                "parent": it["parent"],
                "npz": {k: it["npz"][k] for k in ("obs_xy", "grid_m", "true_params")},
            }
            for it in items
        ]

    cal_lite = _lite(cal_items)
    test_lite = _lite(test_items)
    dec_lite = _lite(dec_items)

    gnn_posts = {
        "cal": [[predict_posterior(m, it["graph"]) for it in cal_items] for m in models],
        "test": [[predict_posterior(m, it["graph"]) for it in test_items] for m in models],
        "dec": [[predict_posterior(m, it["graph"]) for it in dec_items] for m in models],
    }

    passive_test_raw = {}
    passive_cal_raw = {}
    passive_dec_raw = {}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for arm in PASSIVE_ARMS:
            use_seeds = cfg["seeds"] if "gnn" in arm else [0]
            passive_cal_raw[arm] = []
            passive_test_raw[arm] = []
            passive_dec_raw[arm] = []
            for s_idx, seed in enumerate(use_seeds):
                gp_cal = gnn_posts["cal"][s_idx] if "gnn" in arm else [None] * len(cal_items)
                gp_test = gnn_posts["test"][s_idx] if "gnn" in arm else [None] * len(test_items)
                gp_dec = gnn_posts["dec"][s_idx] if "gnn" in arm else [None] * len(dec_items)
                passive_cal_raw[arm].append(
                    list(ex.map(_passive_worker, [(arm, it, cfg, tau_map, seed * 1000, gp) for it, gp in zip(cal_lite, gp_cal, strict=True)]))
                )
                passive_test_raw[arm].append(
                    list(ex.map(_passive_worker, [(arm, it, cfg, tau_map, seed * 1000, gp) for it, gp in zip(test_lite, gp_test, strict=True)]))
                )
                passive_dec_raw[arm].append(
                    list(ex.map(_passive_worker, [(arm, it, cfg, tau_map, seed * 1000, gp) for it, gp in zip(dec_lite, gp_dec, strict=True)]))
                )
    print(f"[phase 2B] evaluated in {perf_counter() - t_2b:.1f}s", flush=True)

    passive_summary = {}
    passive_conf = {}
    for arm in PASSIVE_ARMS:
        seed_metrics = [[_parent_metrics(it, res) for it, res in zip(test_items, rl, strict=True)] for rl in passive_test_raw[arm]]
        passive_summary[arm] = _aggregate_seed_metrics(seed_metrics)
        # Conformal averaged across seeds
        confs = [
            _conformal_scores_and_widths(cal_items, cl, test_items, tl, cfg["alpha"])
            for cl, tl in zip(passive_cal_raw[arm], passive_test_raw[arm], strict=True)
        ]
        passive_conf[arm] = {
            "q": float(np.mean([c["q"] for c in confs])),
            "covered": float(np.mean([c["covered"] for c in confs])),
            "n": len(test_items),
            "coverage": float(np.mean([c["coverage"] for c in confs])),
            "median_width_mm": float(np.mean([c["median_width_mm"] for c in confs])),
            "mean_width_mm": float(np.mean([c["mean_width_mm"] for c in confs])),
        }
        passive_summary[arm]["conformal"] = passive_conf[arm]

    # 5. Evaluate Phase 2C (3 Active 1-Probe Arms) on test & decisions (parallelized!)
    print("[phase 2C] evaluating 3 active 1-probe arms on test and decisions...", flush=True)
    t_2c = perf_counter()
    active_test_raw = {}
    active_dec_raw = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for arm in ACTIVE_ARMS:
            use_seeds = cfg["seeds"] if arm != "prior_eig_probe" else [0]
            active_test_raw[arm] = []
            active_dec_raw[arm] = []
            for s_idx, seed in enumerate(use_seeds):
                gp_test = gnn_posts["test"][s_idx] if arm != "prior_eig_probe" else [None] * len(test_items)
                gp_dec = gnn_posts["dec"][s_idx] if arm != "prior_eig_probe" else [None] * len(dec_items)
                s1_test = passive_test_raw["prior_smc"][0] if arm == "prior_eig_probe" else passive_test_raw["gnn_smc"][s_idx]
                s1_dec = passive_dec_raw["prior_smc"][0] if arm == "prior_eig_probe" else passive_dec_raw["gnn_smc"][s_idx]
                active_test_raw[arm].append(
                    list(
                        ex.map(
                            _active_worker,
                            [
                                (arm, it, cfg, tau_map, seed * 1000, s1, gp)
                                for it, s1, gp in zip(test_lite, s1_test, gp_test, strict=True)
                            ],
                        )
                    )
                )
                active_dec_raw[arm].append(
                    list(
                        ex.map(
                            _active_worker,
                            [
                                (arm, it, cfg, tau_map, seed * 1000, s1, gp)
                                for it, s1, gp in zip(dec_lite, s1_dec, gp_dec, strict=True)
                            ],
                        )
                    )
                )
    print(f"[phase 2C] evaluated in {perf_counter() - t_2c:.1f}s", flush=True)

    # Evaluate active arms BOTH on strictly held-out edits (excluding u=0 AND u_probe) and on all u != 0
    active_summary = {}
    active_summary_all_edits = {}
    for arm in ACTIVE_ARMS:
        sm_heldout = [
            [_parent_metrics(it, res, exclude_indices=[res["probe_idx"]]) for it, res in zip(test_items, rl, strict=True)]
            for rl in active_test_raw[arm]
        ]
        sm_all = [
            [_parent_metrics(it, res, exclude_indices=None) for it, res in zip(test_items, rl, strict=True)]
            for rl in active_test_raw[arm]
        ]
        active_summary[arm] = _aggregate_seed_metrics(sm_heldout)
        active_summary_all_edits[arm] = _aggregate_seed_metrics(sm_all)

    # 6. Paired bootstrap contrasts (Phase 2B & Phase 2C)
    nb = cfg["bootstrap_draws"]
    c2b_1920 = {
        f"gnn_smc_minus_{other}_mm": _paired_contrast(
            passive_summary["gnn_smc"]["_per_parent_recv_1920"],
            passive_summary[other]["_per_parent_recv_1920"],
            nb,
            101 + idx,
        )
        for idx, other in enumerate(("prior_analytic", "map_opt", "gnn_amortized", "prior_is", "prior_smc"))
    }
    c2b_3840 = {
        f"gnn_smc_minus_{other}_mm": _paired_contrast(
            passive_summary["gnn_smc"]["_per_parent_recv_3840"],
            passive_summary[other]["_per_parent_recv_3840"],
            nb,
            201 + idx,
        )
        for idx, other in enumerate(("prior_analytic", "map_opt", "gnn_amortized", "prior_is", "prior_smc"))
    }
    c2b_ess = {
        "gnn_smc_minus_prior_smc": _paired_contrast(
            passive_summary["gnn_smc"]["_per_parent_ess"],
            passive_summary["prior_smc"]["_per_parent_ess"],
            nb,
            301,
        )
    }

    untouched_idx = [i for i, it in enumerate(test_items) if not it["meta"]["receiver_touched_u0"]]
    c2c = {
        "gnn_eig_minus_passive_gnn_smc_mm": _paired_contrast(
            active_summary["gnn_eig_probe"]["_per_parent_recv_1920"],
            passive_summary["gnn_smc"]["_per_parent_recv_1920"],
            nb,
            401,
        ),
        "gnn_eig_minus_random_probe_mm": _paired_contrast(
            active_summary["gnn_eig_probe"]["_per_parent_recv_1920"],
            active_summary["random_probe"]["_per_parent_recv_1920"],
            nb,
            402,
        ),
        "gnn_eig_minus_prior_eig_probe_mm": _paired_contrast(
            active_summary["gnn_eig_probe"]["_per_parent_recv_1920"],
            active_summary["prior_eig_probe"]["_per_parent_recv_1920"],
            nb,
            403,
        ),
        "gnn_eig_minus_passive_mass_mae_untouched": _paired_contrast(
            [active_summary["gnn_eig_probe"]["_per_parent_mass_mae"][i] for i in untouched_idx],
            [passive_summary["gnn_smc"]["_per_parent_mass_mae"][i] for i in untouched_idx],
            nb,
            404,
        ),
        "gnn_eig_minus_random_mass_mae_untouched": _paired_contrast(
            [active_summary["gnn_eig_probe"]["_per_parent_mass_mae"][i] for i in untouched_idx],
            [active_summary["random_probe"]["_per_parent_mass_mae"][i] for i in untouched_idx],
            nb,
            405,
        ),
    }

    # 7. Decisions (both passive 0-probe + 1-verify and active 1-probe + 1-verify)
    all_dec_raw = {**passive_dec_raw, **active_dec_raw}
    decisions = _eval_decisions(dec_items, all_dec_raw, cfg)

    # 8. Timing benchmark
    timing = _timing_benchmark(test_items, models[0], cfg, tau_map)

    # 9. Gallery parent for Phase 2C figure: first u=0 untouched test parent where gnn_eig_probe hits receiver & improves RMSE
    gallery = None
    for i, it in enumerate(test_items):
        if it["meta"]["receiver_touched_u0"]:
            continue
        r_pass = passive_test_raw["gnn_smc"][0][i]
        r_act = active_test_raw["gnn_eig_probe"][0][i]
        if not r_act["probe_touched"]:
            continue
        m_pass = _parent_metrics(it, r_pass)
        m_act = _parent_metrics(it, r_act, exclude_indices=[r_act["probe_idx"]])
        if m_act["recv_mm_1920"] < m_pass["recv_mm_1920"] - 10.0 and it["npz"]["travels_1920"].max() > 0.5:
            gallery = {
                "parent": int(it["parent"]),
                "true_params": it["npz"]["true_params"].tolist(),
                "passive_theta": r_pass["post_mean"].tolist(),
                "active_theta": r_act["post_mean"].tolist(),
                "u_probe_mm": float(r_act["u_probe"] * 1000.0),
                "probe_idx": int(r_act["probe_idx"]),
                "grid_mm": (it["npz"]["grid_m"] * 1000.0).tolist(),
                "true_travel_mm": (it["npz"]["travels_1920"] * 1000.0).tolist(),
                "prior_travel_mm": (passive_test_raw["prior_analytic"][0][i]["rollout"]["mean_travel"] * 1000.0).tolist(),
                "passive_travel_mm": (r_pass["rollout"]["mean_travel"] * 1000.0).tolist(),
                "passive_sd_mm": (r_pass["rollout"]["sd_travel"] * 1000.0).tolist(),
                "active_travel_mm": (r_act["rollout"]["mean_travel"] * 1000.0).tolist(),
                "active_sd_mm": (r_act["rollout"]["sd_travel"] * 1000.0).tolist(),
                "passive_rmse_mm": float(m_pass["recv_mm_1920"]),
                "active_rmse_mm": float(m_act["recv_mm_1920"]),
            }
            break

    # 10. Evaluate predeclared gates honestly
    gate_2b = (
        c2b_1920["gnn_smc_minus_prior_analytic_mm"]["ci95"][1] < 0.0
        and c2b_1920["gnn_smc_minus_map_opt_mm"]["ci95"][1] < 0.0
        and c2b_1920["gnn_smc_minus_gnn_amortized_mm"]["ci95"][1] < 0.0
        and c2b_1920["gnn_smc_minus_prior_smc_mm"]["ci95"][1] < 0.0
        and passive_summary["gnn_smc"]["median_ess"] >= cfg["val_min_median_ess"]
        and passive_conf["gnn_smc"]["coverage"] >= 0.85
        and passive_conf["gnn_smc"]["median_width_mm"] < passive_conf["prior_smc"]["median_width_mm"]
    )
    gate_2c = (
        c2c["gnn_eig_minus_passive_gnn_smc_mm"]["ci95"][1] < 0.0
        and c2c["gnn_eig_minus_random_probe_mm"]["mean"] < 0.0
        and c2c["gnn_eig_minus_prior_eig_probe_mm"]["mean"] < 0.0
        and c2c["gnn_eig_minus_passive_mass_mae_untouched"]["ci95"][1] < 0.0
    )

    # Strip private per-parent arrays before saving compact JSON
    def strip_private(d):
        return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in d.items()}

    results = {
        "kind": cfg["kind"],
        "protocol_sha": proto,
        "val_nlls": val_nlls,
        "chosen_taus_m": tau_map,
        "val_tau_sweep": tau_sweep,
        "passive_test": strip_private(passive_summary),
        "active_test_heldout_edits": strip_private(active_summary),
        "active_test_all_edits": strip_private(active_summary_all_edits),
        "contrasts_2b_1920": c2b_1920,
        "contrasts_2b_3840": c2b_3840,
        "contrasts_2b_ess": c2b_ess,
        "contrasts_2c": c2c,
        "decisions": decisions,
        "timing": timing,
        "gallery": gallery,
        "gate_2b_passed": bool(gate_2b),
        "gate_2c_passed": bool(gate_2c),
    }
    write(root / "results.json", results)
    write(root / "report-kind.json", {"kind": cfg["kind"]})
    print(f"\n=== DONE === gate_2b_passed={gate_2b} | gate_2c_passed={gate_2c}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Phase 2B (Tempered MIS-SMC) + Phase 2C (Active 1-Probe EIG) study.")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)


if __name__ == "__main__":
    main()
