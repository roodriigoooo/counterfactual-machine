"""Post-outcome decomposition of the ranked repair study. No new simulations.

For each command compare nested hindsight forecast families. For each
solvable scene separately test necessary conditions for the fitted
decision at its original cutoff. No oracle here defines a usable policy.
"""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from .factor_repairs import _write
from .rank_study import _encode, _records
from .repair_calibration import _stratified_draws
from .response_bank import _digest
from .response_study import _subset, _summary
from .response_support import limits

KIND = "response-support-v1"
PARTS = ("outside", "interior", "rank_restriction", "weight_choice")
STAGES = ("solvable", "support", "unrestricted", "rank", "forecast", "selected")
LOWERS = ("max_support_m", "unrestricted_lower_m", "rank_lower_m", "forecast_lower_m")


def attainable(diag, robust, goal, winner, accepted):
    """Existence of a truly robust command at each nested stage, per seed."""
    robust = np.asarray(robust, bool)
    eligible = np.stack([np.asarray(diag[k]) >= goal for k in LOWERS])
    if eligible.shape[1:] != robust.shape or np.any(eligible[1:] & ~eligible[:-1]):
        raise ArithmeticError("Decision feasibility is not nested")
    if accepted and not eligible[-1, winner]:
        raise ArithmeticError("Selected command does not clear its forecast cutoff")
    stages = np.r_[robust.any(), (eligible & robust).any(1), accepted and robust[winner]]
    return dict(zip(STAGES, stages.tolist(), strict=True))


def measure(root, split):
    def load(f):
        return json.loads((root / f).read_text())

    source = "results.json" if split == "evaluation" else "calibration-scores.json"
    cfg, bounds, fit = load("protocol.json"), load("bounds.json"), load("training.json")
    files = ("protocol.json", "training.json", "bounds.json", "calibration-scores.json", source)
    hashes = {f: _digest(root / f) for f in files}
    if (
        cfg["protocol"] != "response-ranks-v1"
        or cfg != fit["bank"]
        or bounds["training_sha256"] != hashes["training.json"]
        or bounds["protocol_sha256"] != hashes["protocol.json"]
        or bounds["scores_sha256"] != hashes["calibration-scores.json"]
    ):
        raise ValueError("Inconsistent training or calibration provenance")
    matrix = np.asarray(fit["models"]["conditional"]["coefficient"])
    records = load(source)
    if split == "evaluation":
        if (
            records["calibration"] != bounds
            or records["models"] != fit["models"]
            or records["protocol"] != cfg
        ):
            raise ValueError("Evaluation is not paired with these fitted settings")
        records = records["rows"]
    rows = []
    example = None
    goal = cfg["goal_m"]
    for (_, info, inputs), row in zip(_records(root, cfg, split), records, strict=True):
        if any(info[k] != row[k] for k in ("inputs_sha256", "labels_sha256", "parent", "n")):
            raise ValueError("Unmatched score row and simulations")
        target = np.asarray(row["worst_m"])
        runs = []
        for j, seed in enumerate(cfg["seeds"]):
            rep = _encode(info["commands"], inputs, cfg, j)
            trial = row["runs"][str(seed)]["arms"]["conditional"]
            q = bounds["bounds"][f"{row['n']}/{seed}/conditional"]["q"]
            diag = limits(rep, target, matrix, q, cfg["spread_floor_m"])
            components = np.asarray(diag["components_mm"])
            np.testing.assert_allclose(components.sum(1), trial["crps_mm"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(
                diag["forecast_lower_m"],
                np.asarray(trial["mu_m"]) - q * np.asarray(trial["sd_m"]),
                atol=1e-11,
                rtol=0,
            )
            cover = attainable(diag, target >= goal, goal, trial["winner"], trial["z"] >= q)
            runs.append(
                {
                    **diag,
                    "seed": seed,
                    "stages": cover,
                    "accepted": trial["z"] >= q,
                    "winner": trial["winner"],
                    "winner_robust": bool(target[trial["winner"]] >= goal),
                    "z": trial["z"],
                    "q": q,
                }
            )
            # For the illustration only, retain the largest interior gap penalty in seed zero.
            i = int(components[:, 1].argmax())
            if j == 0 and components[i, 1] > (example or {}).get("loss_mm", 0):
                x = rep.support[i]
                y = target[i]
                example = {
                    "parent": row["parent"],
                    "command": row["labels"][i],
                    "seed": seed,
                    "target_mm": float(1000 * y),
                    "loss_mm": float(components[i, 1]),
                    "left_mm": float(1000 * x[x < y].max()),
                    "right_mm": float(1000 * x[x > y].min()),
                }
        rows.append({k: row[k] for k in ("parent", "n", "labels", "unchanged", "worst_m")} | {"runs": runs})
    return rows, cfg, example, hashes


def summarize(rows, draws):
    """Resample whole parents, averaging seeds and effective commands inside a parent."""
    indices = _stratified_draws(rows, draws)
    stable = [np.asarray(r["unchanged"], bool) for r in rows]
    parts = [np.mean([run["components_mm"] for run in r["runs"]], axis=0) for r in rows]
    scores = {k: [values[:, j] for values in parts] for j, k in enumerate(PARTS)}
    scores["support"] = [v[:, :2].sum(1) for v in parts]
    scores["fitted"] = [v.sum(1) for v in parts]
    for k in ("floor_direct_mm", "floor_filtered_mm"):
        scores[k] = [np.mean([s[k] for s in r["runs"]], axis=0) for r in rows]
    losses = {}
    for k, v in scores.items():
        losses[k] = {
            "all": _summary(np.array([a.mean() for a in v]), indices),
            "unchanged": _subset(v, stable, indices),
            "changed": _subset(v, [~m for m in stable], indices),
        }

    def count(values):
        n = len(rows)
        return {
            "per_seed": values.sum(0).tolist(),
            "parents": _summary(n * values.mean(1), indices),
            "proportion": _summary(values.mean(1), indices),
        }

    feasible = {k: np.array([[s["stages"][k] for s in r["runs"]] for r in rows], int) for k in STAGES}
    lost = {b: count(feasible[a] - feasible[b]) for a, b in pairwise(STAGES)}
    accepted = np.array([[s["accepted"] for s in r["runs"]] for r in rows], int)
    ranked = np.array([[s["winner_robust"] for s in r["runs"]] for r in rows], int)
    np.testing.assert_array_equal(ranked * accepted, feasible["selected"])
    return {
        "parents": len(rows),
        "commands": sum(len(v) for v in parts),
        "max_gap_mm": max(s["max_gap_mm"] for r in rows for s in r["runs"]),
        "crps_mm": losses,
        "counts": {k: count(m) for k, m in feasible.items()},
        "excluded": lost,
        "best_ranked": count(ranked),
        "missed_ranking": count(feasible["solvable"] - ranked),
        "missed_screen": count(ranked * (1 - accepted)),
        "failed_if_always": count(1 - ranked),
        "abstain_on_solvable": count((1 - accepted) * feasible["solvable"]),
        "wrong_on_solvable": count(accepted * feasible["solvable"] - feasible["selected"]),
    }


def run(source, output, split):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("results.json", "report-kind.json")):
        raise FileExistsError(output)
    rows, cfg, example, hashes = measure(source, split)
    stats = summarize(rows, cfg["bootstrap_draws"])
    code = {
        k: _digest(Path(__file__).with_name(k + ".py"))
        for k in ("rank_limits", "response_support", "predictive_weights", "rank_study", "response_ranks")
    }
    record = {
        "split": split,
        "source": str(source),
        "source_sha256": hashes,
        "code_sha256": code,
        "goal_m": cfg["goal_m"],
        "seeds": cfg["seeds"],
        "summary": stats,
        "example": example,
        "rows": rows,
    }
    _write(output / "results.json", record)
    _write(output / "report-kind.json", {"kind": KIND})
    print("Hindsight CRPS components in mm", {k: stats["crps_mm"][k]["all"]["mean"] for k in PARTS})
    print("Solvable parents remaining", {k: v["parents"]["mean"] for k, v in stats["counts"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/response-support"))
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="evaluation")
    args = parser.parse_args()
    run(args.source, args.output, args.split)
