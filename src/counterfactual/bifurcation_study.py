"""Phase 1B study: Edit-manifold 1D chain CRF, multi-branch conformal sets, and robust selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .edit_manifold import (
    ARMS,
    branch_nonconformity,
    calibrate_conformal,
    candidate_branches,
    encode_manifold,
    evaluate_coverage,
    fit_chain_crf,
    interior_grid,
    predict_crf_marginals,
    prediction_sets,
    select_minimal_edit,
)
from .relay_encounter import load, sha, write
from .relay_forecast import layout
from .relay_probability import estimate
from .relay_world import release

CONFIG = Path("configs/bifurcation-conformal.json")
ROOT = Path("artifacts/bifurcation-conformal")
SPLITS = ("fit", "calibration_a", "calibration_b", "test", "decisions")


def record_parent(job, root, cfg):
    split, parent = job
    out_path = root / "parents" / f"{parent}.json"
    proto = sha(CONFIG)
    if out_path.exists():
        cached = load(out_path)
        if cached["protocol"] == proto and cached["split"] == split:
            return
    world = layout(parent, True)
    grid = interior_grid(world, cfg["grid"], cfg["epsilon_m"])
    manifold = encode_manifold(world, grid)

    offsets = cfg["offsets_m"]
    ref_hz = cfg["reference_hz"]
    targets = np.empty((len(grid), len(offsets) * len(ref_hz)), dtype=float)
    center_1920 = np.empty(len(grid), dtype=float)
    zero_idx = len(grid) // 2

    for i, u in enumerate(grid):
        col = 0
        for hz in ref_hz:
            for d in offsets:
                _, _, travel = release(world, float(u + d), hz)
                targets[i, col] = travel
                if hz == 1920 and d == 0.0:
                    center_1920[i] = travel
                col += 1

    max_jump = np.abs(targets - manifold["travel_1920"][:, None]).max(axis=1)
    labels = (max_jump > cfg["jump_threshold_m"]).astype(int)

    payload = {
        "protocol": proto,
        "split": split,
        "parent": parent,
        "grid_m": grid.tolist(),
        "zero_idx": zero_idx,
        "manifold": {k: v.tolist() for k, v in manifold.items()},
        "targets_m": targets.tolist(),
        "center_1920_m": center_1920.tolist(),
        "max_jump_m": max_jump.tolist(),
        "bifurcation_label": labels.tolist(),
    }
    write(out_path, payload)


def load_split(root, split, cfg):
    start, count = cfg[split]
    proto = sha(CONFIG)
    records = []
    for p in range(start, start + count):
        rec = load(root / "parents" / f"{p}.json")
        if rec["protocol"] != proto or rec["split"] != split:
            raise ValueError(f"Mismatched record for parent {p}")
        m = {k: np.asarray(v) for k, v in rec["manifold"].items()}
        m["routes"] = m["routes"].astype(int)
        m["has_transfer"] = m["has_transfer"].astype(bool)
        records.append(
            {
                "parent": p,
                "grid": np.asarray(rec["grid_m"], dtype=float),
                "zero_idx": int(rec["zero_idx"]),
                "manifold": m,
                "targets": np.asarray(rec["targets_m"], dtype=float),
                "center_1920": np.asarray(rec["center_1920_m"], dtype=float),
                "labels": np.asarray(rec["bifurcation_label"], dtype=int),
            }
        )
    return records


def fit_node_only_logistic(manifolds, labels_list, reg=0.05):
    """Matched node-only ablation (identical features and L-BFGS solver, zero pairwise weights)."""
    model = fit_chain_crf(manifolds, labels_list, reg=reg)
    # Refit with pairwise weights frozen at zero
    nx_mean = np.asarray(model["nx_mean"])
    nx_sd = np.asarray(model["nx_sd"])
    nz_list = [
        torch.as_tensor(np.clip((m["node_x"] - nx_mean) / nx_sd, -6.0, 6.0), dtype=torch.float64)
        for m in manifolds
    ]
    y_list = [torch.as_tensor(y, dtype=torch.float64) for y in labels_list]
    w_u = torch.zeros(nz_list[0].shape[1], dtype=torch.float64, requires_grad=True)
    b_u = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w_u, b_u],
        max_iter=150,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        total = sum(
            torch.nn.functional.binary_cross_entropy_with_logits(nz @ w_u + b_u, y, reduction="sum")
            for nz, y in zip(nz_list, y_list, strict=True)
        )
        loss = total / len(manifolds) + reg * w_u.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {
        **model,
        "w_u": w_u.detach().tolist(),
        "b_u": float(b_u.detach()),
        "w_e": np.zeros_like(model["w_e"]).tolist(),
    }


def score_classifier(records, model):
    briers, loglosses, accs = [], [], []
    for rec in records:
        p = np.clip(predict_crf_marginals(rec["manifold"], model), 1e-12, 1.0 - 1e-12)
        y = rec["labels"].astype(float)
        briers.append(float(np.mean((p - y) ** 2)))
        loglosses.append(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))
        accs.append(float(np.mean((p >= 0.5) == (y >= 0.5))))
    return np.asarray(briers), np.asarray(loglosses), np.asarray(accs)


def run(root, workers):
    cfg = load(CONFIG)
    torch.set_num_threads(1)

    jobs = [
        (split, p)
        for split in SPLITS
        for p in range(cfg[split][0], sum(cfg[split]))
    ]
    if len({p for _, p in jobs}) != len(jobs):
        raise ValueError("Parent splits overlap")

    with ProcessPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(partial(record_parent, root=root, cfg=cfg), jobs), 1):
            if n % 40 == 0 or n == len(jobs):
                print(f"Recorded {n}/{len(jobs)} bifurcation parents", flush=True)

    fit_recs = load_split(root, "fit", cfg)
    cal_a_recs = load_split(root, "calibration_a", cfg)
    cal_b_recs = load_split(root, "calibration_b", cfg)
    test_recs = load_split(root, "test", cfg)
    dec_recs = load_split(root, "decisions", cfg)

    crf_model = fit_chain_crf(
        [r["manifold"] for r in fit_recs],
        [r["labels"] for r in fit_recs],
        reg=cfg["crf_reg"],
    )
    node_model = fit_node_only_logistic(
        [r["manifold"] for r in fit_recs],
        [r["labels"] for r in fit_recs],
        reg=cfg["crf_reg"],
    )
    write(root / "crf_model.json", dict(protocol=sha(CONFIG), crf=crf_model, node_only=node_model))

    # Classifier evaluation on 64 fresh test parents
    crf_brier, crf_ll, crf_acc = score_classifier(test_recs, crf_model)
    node_brier, node_ll, node_acc = score_classifier(test_recs, node_model)
    clf_summary = {
        "positive_rate_test": float(np.mean([r["labels"].mean() for r in test_recs])),
        "crf_brier": float(crf_brier.mean()),
        "node_only_brier": float(node_brier.mean()),
        "crf_minus_node_brier": estimate(crf_brier - node_brier, cfg["seed"], cfg["bootstrap"]),
        "crf_logloss": float(crf_ll.mean()),
        "node_only_logloss": float(node_ll.mean()),
        "crf_minus_node_logloss": estimate(crf_ll - node_ll, cfg["seed"], cfg["bootstrap"]),
        "crf_accuracy": float(crf_acc.mean()),
        "node_only_accuracy": float(node_acc.mean()),
    }

    # Precompute CRF probabilities and branch specs for cal_a, cal_b, test, decisions
    def branches_for(recs, arm):
        out = []
        for r in recs:
            p = predict_crf_marginals(r["manifold"], crf_model) if arm == "crf_multibranch" else None
            out.append(candidate_branches(r["manifold"], arm, crf_prob=p, branch_threshold=cfg["crf_branch_threshold"]))
        return out

    conformal_report = {}
    width_by_cal = {"calibration_a": {}, "calibration_b": {}}
    cal_q_a = {}

    for arm in ARMS:
        br_a = branches_for(cal_a_recs, arm)
        br_b = branches_for(cal_b_recs, arm)
        br_t = branches_for(test_recs, arm)

        scores_a = [branch_nonconformity(b, r["targets"]) for b, r in zip(br_a, cal_a_recs, strict=True)]
        scores_b = [branch_nonconformity(b, r["targets"]) for b, r in zip(br_b, cal_b_recs, strict=True)]
        qa, rank_a = calibrate_conformal(scores_a, cfg["alpha"])
        qb, rank_b = calibrate_conformal(scores_b, cfg["alpha"])
        cal_q_a[arm] = qa

        arm_res = {}
        for cal_name, q, rank in [("calibration_a", qa, rank_a), ("calibration_b", qb, rank_b)]:
            covered_parents = 0
            covered_edits = 0
            total_edits = 0
            parent_mean_widths_mm = []
            all_widths_mm = []
            multimodal_edits = 0
            for b, r in zip(br_t, test_recs, strict=True):
                ok_p, ok_e = evaluate_coverage(b, r["targets"], q)
                covered_parents += int(ok_p)
                covered_edits += int(ok_e.sum())
                total_edits += len(ok_e)
                _, widths, _, n_comp = prediction_sets(b, q)
                w_mm = 1000.0 * widths
                parent_mean_widths_mm.append(float(w_mm.mean()))
                all_widths_mm.extend(w_mm.tolist())
                multimodal_edits += int((n_comp >= 2).sum())

            pmw = np.asarray(parent_mean_widths_mm)
            width_by_cal[cal_name][arm] = pmw
            arm_res[cal_name] = {
                "q": q,
                "rank": rank,
                "covered_parents": covered_parents,
                "test_parents": len(test_recs),
                "coverage_rate": covered_parents / len(test_recs),
                "edit_coverage_rate": covered_edits / total_edits,
                "mean_width_mm": float(pmw.mean()),
                "median_width_mm": float(np.median(all_widths_mm)),
                "p90_width_mm": float(np.quantile(all_widths_mm, 0.9)),
                "multimodal_edits": multimodal_edits,
                "total_edits": total_edits,
                "parent_mean_widths_mm": pmw.tolist(),
            }
        conformal_report[arm] = arm_res

    width_contrasts = {}
    for cal_name in ("calibration_a", "calibration_b"):
        w = width_by_cal[cal_name]
        width_contrasts[cal_name] = {
            f"{a}_minus_{b}_mm": estimate(w[a] - w[b], cfg["seed"], cfg["bootstrap"])
            for a, b in [
                ("crf_multibranch", "unimodal_const"),
                ("crf_multibranch", "unimodal_slope"),
                ("crf_multibranch", "heuristic_multibranch"),
                ("heuristic_multibranch", "unimodal_slope"),
            ]
        }

    # Decision trial on 48 fresh parents using calibration_a frozen thresholds
    target_m = cfg["target_travel_m"]
    failing = [r for r in dec_recs if r["center_1920"][r["zero_idx"]] < target_m]
    oracle_robust = sum(
        any(
            i != r["zero_idx"] and bool(np.all(r["targets"][i] >= target_m))
            for i in range(len(r["grid"]))
        )
        for r in failing
    )

    decision_report = {
        "total_parents": len(dec_recs),
        "initially_failing": len(failing),
        "oracle_all10_solvable": int(oracle_robust),
        "arms": {},
    }

    dec_arms = ("nominal_1920", *ARMS)
    per_arm_robust_vec = {}
    for arm in dec_arms:
        proposed = 0
        center_ok = 0
        all10_ok = 0
        false_robust = 0
        edit_costs_mm = []
        robust_vec = []
        for r in failing:
            if arm == "nominal_1920":
                lowers = r["manifold"]["travel_1920"]
            else:
                p = predict_crf_marginals(r["manifold"], crf_model) if arm == "crf_multibranch" else None
                br = candidate_branches(r["manifold"], arm, crf_prob=p, branch_threshold=cfg["crf_branch_threshold"])
                _, _, lowers, _ = prediction_sets(br, cal_q_a[arm])
            idx = select_minimal_edit(r["grid"], lowers, target_m, zero_idx=r["zero_idx"])
            if idx is None:
                robust_vec.append(0.0)
                continue
            proposed += 1
            c_ok = bool(r["center_1920"][idx] >= target_m)
            a_ok = bool(np.all(r["targets"][idx] >= target_m))
            center_ok += int(c_ok)
            all10_ok += int(a_ok)
            false_robust += int(not a_ok)
            edit_costs_mm.append(1000.0 * abs(float(r["grid"][idx])))
            robust_vec.append(1.0 if a_ok else 0.0)
        per_arm_robust_vec[arm] = np.asarray(robust_vec)
        decision_report["arms"][arm] = {
            "proposed": proposed,
            "center_verified": center_ok,
            "all10_robust": all10_ok,
            "false_robust": false_robust,
            "false_robust_rate": (false_robust / proposed) if proposed else 0.0,
            "unconditional_robust_rate": all10_ok / max(1, len(failing)),
            "mean_edit_mm": float(np.mean(edit_costs_mm)) if edit_costs_mm else None,
        }

    # Pick fixed-order gallery test parent with a clear multimodal bifurcation set
    gallery = None
    for r in test_recs:
        p = predict_crf_marginals(r["manifold"], crf_model)
        br_crf = candidate_branches(r["manifold"], "crf_multibranch", crf_prob=p, branch_threshold=cfg["crf_branch_threshold"])
        br_uni = candidate_branches(r["manifold"], "unimodal_slope")
        sets_crf, w_crf, low_crf, nc_crf = prediction_sets(br_crf, cal_q_a["crf_multibranch"])
        sets_uni, w_uni, low_uni, _ = prediction_sets(br_uni, cal_q_a["unimodal_slope"])
        if np.any(nc_crf >= 2) and r["labels"].sum() >= 2 and r["targets"].max() >= 0.4:
            gallery = {
                "parent": r["parent"],
                "grid_mm": (1000.0 * r["grid"]).tolist(),
                "travel_1920_mm": (1000.0 * r["manifold"]["travel_1920"]).tolist(),
                "routes": r["manifold"]["routes"].tolist(),
                "targets_mm": (1000.0 * r["targets"]).tolist(),
                "crf_prob": p.tolist(),
                "crf_sets_mm": [[[1000.0 * lo, 1000.0 * hi] for lo, hi in s] for s in sets_crf],
                "unimodal_slope_sets_mm": [[[1000.0 * lo, 1000.0 * hi] for lo, hi in s] for s in sets_uni],
                "crf_mean_width_mm": float(1000.0 * w_crf.mean()),
                "unimodal_slope_mean_width_mm": float(1000.0 * w_uni.mean()),
            }
            break

    gate_passed = (
        conformal_report["crf_multibranch"]["calibration_a"]["coverage_rate"] >= 0.85
        and conformal_report["crf_multibranch"]["calibration_b"]["coverage_rate"] >= 0.85
        and width_contrasts["calibration_a"]["crf_multibranch_minus_unimodal_slope_mm"]["ci95"][1] < 0.0
        and width_contrasts["calibration_b"]["crf_multibranch_minus_unimodal_slope_mm"]["ci95"][1] < 0.0
        and decision_report["arms"]["crf_multibranch"]["false_robust_rate"]
        < decision_report["arms"]["nominal_1920"]["false_robust_rate"]
    )

    summary = {
        "protocol": sha(CONFIG),
        "gate_passed": bool(gate_passed),
        "classifier": clf_summary,
        "conformal": conformal_report,
        "width_contrasts": width_contrasts,
        "decisions": decision_report,
        "gallery": gallery,
    }
    write(root / "results.json", summary)
    write(root / "report-kind.json", {"kind": "bifurcation-conformal-v1"})

    print(f"\nGate passed: {gate_passed}")
    print(f"CRF vs Node-only Brier: {clf_summary['crf_brier']:.4f} vs {clf_summary['node_only_brier']:.4f} "
          f"(diff={clf_summary['crf_minus_node_brier']['mean']:+.4f}, CI={clf_summary['crf_minus_node_brier']['ci95']})")
    for cal_name in ("calibration_a", "calibration_b"):
        print(f"\n=== Conformal ({cal_name}, n=64 -> test n=64, 170 realizations/parent) ===")
        for arm in ARMS:
            c = conformal_report[arm][cal_name]
            print(f"  {arm:22s}: cov={c['covered_parents']:2d}/64 ({100*c['coverage_rate']:5.1f}%) "
                  f"mean_w={c['mean_width_mm']:6.1f}mm med_w={c['median_width_mm']:5.1f}mm "
                  f"multimodal={c['multimodal_edits']:3d}/{c['total_edits']}")
    print(f"\n=== Decisions (48 fresh parents: {decision_report['initially_failing']} failing, {decision_report['oracle_all10_solvable']} oracle all-10 solvable) ===")
    for arm in dec_arms:
        d = decision_report["arms"][arm]
        print(f"  {arm:22s}: proposed={d['proposed']:2d} center_ok={d['center_verified']:2d} "
              f"all10_ok={d['all10_robust']:2d} false_robust={d['false_robust']:2d} ({100*d['false_robust_rate']:4.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
