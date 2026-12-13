"""Does the early contact representation survive predictive compression and selection?"""

import argparse
import json
from pathlib import Path

import numpy as np

from .factor_repairs import _write
from .rank_study import _labels, _score_blind, choose
from .receiver_sensor import filter_peaks
from .repair_calibration import _stratified_draws
from .response_bank import _digest
from .response_ranks import Marginals, encode
from .response_study import _arm_stats, _load, _summary, calibrate
from .route_bank import ARM, _bank_spec
from .route_screen import design, hashes, verify_screen

DECODERS = ("", "direct_", "rank_")


def predict(commands, inputs, cfg, coefficient):
    obs = filter_peaks(
        inputs["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
    )
    runs = {}
    for s, seed in enumerate(cfg["seeds"]):
        estimates = {}
        for i, key in enumerate(ARM):
            rep = encode(
                commands,
                inputs["weights"][s, i],
                inputs["original"][s, i],
                inputs["edited"][s, i],
                obs,
                inputs["unchanged"][s, i],
                shrink_m=cfg["shrink_m"],
                drift_m=cfg["drift_m"],
            )
            w = np.broadcast_to(rep.weights, rep.direct.shape)
            laws = (Marginals(rep.projection, w), Marginals(rep.direct, w), rep.predict(coefficient))
            for prefix, law in zip(DECODERS, laws, strict=True):
                estimates[prefix + key] = choose(commands, law, cfg["goal_m"], cfg["spread_floor_m"])
        runs[str(seed)] = {"arms": estimates}
    return runs


def read(root, split, cfg, coefficient):
    folder = root / split
    screen = json.loads((folder / "screen.json").read_text())
    verify_screen(screen, cfg, split)
    rows = []
    for case in screen:
        if not case["flagged"]:
            continue
        pid = case["parent"]
        info = json.loads((folder / f"{pid}.json").read_text())
        if any(case[k] != info[k] for k in ("parent", "n", "flags", "probe")):
            raise ValueError("Mismatched observation and bank")
        inputs = _load(folder, info, "inputs")
        runs = predict(info["commands"], inputs, cfg, coefficient)
        truth = _labels(root, split, case, info)
        row = _score_blind(info, runs, truth, cfg)
        for key in ("draw_stats", "flags", "frontier", "earliest", "surfaces", "offsets", "simulation_s"):
            row[key] = info[key]
        rows.append(row)
    return rows, {
        str(n): {
            "screened": sum(r["n"] == n for r in screen),
            "eligible": sum(r["n"] == n and r["eligible"] for r in screen),
            "flagged": sum(r["n"] == n and r["flagged"] for r in screen),
            "probe_calls": sum(r.get("probe_calls", 0) for r in screen if r["n"] == n),
        }
        for n in cfg["sizes"]
    }


def _reuse(rows, cfg):
    inf = cfg["inference"]
    draws = [d for r in rows for d in r["draw_stats"]]
    full = len(ARM) * len(cfg["seeds"])
    return {
        "predictive_worlds_per_method": inf["keep"],
        "observed_worlds_per_method": inf["particles"],
        "logical_observation_calls": full * len(rows) * inf["particles"] * 2,
        "logical_forecast_calls": full * sum(r["offsets"] for r in rows) * inf["keep"],
        "distinct_observation_calls": sum(d["observed_calls"] for d in draws),
        "distinct_forecast_calls": sum(d["forecast_calls"] for d in draws),
        "identical_draws": {k: sum(d[f"same_{k}"] for d in draws) for k in ("hard", "nullable")},
        "overlap": {k: float(np.mean([d[f"common_{k}"] for d in draws])) for k in ("hard", "nullable")},
        "fallback": sum(d["fallback"] for d in draws),
        "seed_parent_pairs": len(draws),
        "simulation_median_s": float(np.median([r["simulation_s"] for r in rows])),
    }


def _stratum(delta, mask, indices):
    selected = np.asarray(mask)
    if not selected.any():
        return None
    n = selected[indices].sum(1)
    values = (delta * selected)[indices].sum(1)
    return {
        "parents": int(selected.sum()),
        "mean": float(delta[selected].mean()),
        "ci95": np.quantile(values[n > 0] / n[n > 0], [0.025, 0.975]).tolist(),
    }


def summarize(rows, cfg, bounds):
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    arms, scores, status = {}, {}, {}
    for key in ARM:
        for prefix in DECODERS:
            a = prefix + key
            arms[a], scores[a], status[a], _ = _arm_stats(rows, cfg, bounds, a, indices)

    # Use only the distribution over early opportunities, with no outcome-based subsetting.
    def hit_probability(run):
        return sum(p for p, pattern in zip(run["probability"], run["patterns"], strict=True) if any(pattern))

    hit = np.array([np.mean([hit_probability(d) for d in r["draw_stats"]]) for r in rows])
    ambiguous = np.array([np.mean([1 - max(d["probability"]) for d in r["draw_stats"]]) for r in rows])
    groups = {"likely_hit": hit >= 0.5, "likely_miss": hit < 0.5, "ambiguous": ambiguous >= 0.01}
    pairs = [(p + "continued", p + k) for p in DECODERS for k in ARM if k != "continued"]
    pairs.extend(("rank_" + k, k) for k in ARM)
    changes = {}
    for a, b in pairs:
        delta = scores[a] - scores[b]
        statuses = status[a] - status[b]
        changes[f"{a}-{b}"] = {
            "crps_mm": _summary(delta, indices),
            "by_route_mm": {k: _stratum(delta, mask, indices) for k, mask in groups.items()},
            "robust_yield_pp": _summary(100 * statuses[:, :, 2].mean(1), indices),
            "proposal_rate_pp": _summary(100 * statuses[:, :, 0].mean(1), indices),
            "different_ranked": sum(
                run["arms"][a]["winner"] != run["arms"][b]["winner"]
                for row in rows
                for run in row["runs"].values()
            ),
            "different_acceptance": int(np.count_nonzero(statuses[:, :, 0])),
            "different_success": int(np.count_nonzero(statuses[:, :, 2])),
        }
    primary = changes[cfg["primary"]]
    a, b = (arms[k]["decisions"]["risk"] for k in cfg["primary"].split("-"))
    forecast = primary["crps_mm"]["ci95"][1] < 0
    return {
        "parents": len(rows),
        "commands": sum(len(r["labels"]) for r in rows),
        "solvable": sum(r["solvable"] for r in rows),
        "both_flagged": sum(all(r["flags"]) for r in rows),
        "original_flagged": sum(r["flags"][0] for r in rows),
        "probe_flagged": sum(r["flags"][1] for r in rows),
        "arms": arms,
        "paired": changes,
        "reuse": _reuse(rows, cfg),
        "forecast_gate": forecast,
        "mixture_gate": forecast and changes["continued-hard"]["crps_mm"]["ci95"][1] < 0,
        "decision_gate": primary["robust_yield_pp"]["ci95"][0] > 0 and None not in (a, b) and a <= b,
    }


def run(cfg, root, stage):
    if json.loads((root / "protocol.json").read_text()) != cfg:
        raise ValueError("Changed screening protocol")
    if json.loads((root / "bank.json").read_text()) != _bank_spec(cfg):
        raise ValueError("Changed simulations or bank code")
    if (root / "results.json").exists():
        raise FileExistsError(root)
    model = json.loads(Path(cfg["training"]).read_text())
    matrix = np.asarray(model["models"]["conditional"]["coefficient"])
    frozen = {
        "training_sha256": cfg["training_sha256"],
        "protocol_sha256": _digest(root / "protocol.json"),
        "bank_sha256": _digest(root / "bank.json"),
        "screen_sha256": _digest(root / "calibration/screen.json"),
        "scoring_sha256": hashes(
            (
                "route_decisions",
                "rank_study",
                "response_ranks",
                "receiver_sensor",
                "response_study",
                "repair_calibration",
                "edit_manifold",
            )
        ),
    }
    bounds, scores = root / "bounds.json", root / "calibration-scores.json"
    if stage == "calibrate":
        if bounds.exists() or (root / "evaluation").exists():
            raise FileExistsError("Calibrate once before evaluation")
        rows, counts = read(root, "calibration", cfg, matrix)
        _write(scores, rows)
        values = calibrate(rows, cfg)
        _write(bounds, {**frozen, "scores_sha256": _digest(scores), "screen": counts, "bounds": values})
        print(f"Locked {len(values)} cutoffs from {len(rows)} flagged parents", counts, flush=True)
        return
    lock = json.loads(bounds.read_text())
    if any(lock[k] != v for k, v in frozen.items()) or _digest(scores) != lock["scores_sha256"]:
        raise ValueError("Changed inputs or calibration")
    rows, counts = read(root, "evaluation", cfg, matrix)
    stats = summarize(rows, cfg, lock["bounds"])
    record = {
        "protocol": cfg,
        "calibration": lock,
        "evaluation_screen_sha256": _digest(root / "evaluation/screen.json"),
        "screen": counts,
        "summary": stats,
        "rows": rows,
    }
    _write(root / "results.json", record)
    _write(root / "report-kind.json", {"kind": cfg["protocol"]})
    print(stats["paired"][cfg["primary"]], stats["reuse"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/route-decisions.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/route-decisions"))
    parser.add_argument("--stage", choices=("calibrate", "evaluate"), required=True)
    args = parser.parse_args()
    run(design(args.config), args.output, args.stage)
