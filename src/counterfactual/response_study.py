"""Calibrate and score five fixed laws on the same receiver excursion bank."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .edit_manifold import calibrate_conformal
from .factor_repairs import _write
from .paired_response import decode
from .repair_calibration import _decision_summary, _stratified_draws
from .response_bank import _digest, protocol


def _load(folder, info, split):
    file = folder / split / f"{info['parent']}.npz"
    if _digest(file) != info[split + "_sha256"]:
        raise ValueError(f"Changed bank file {file}")
    with np.load(file, allow_pickle=False) as archive:
        return dict(archive)


def _predict(commands, data, cfg):
    """Choose exactly one command per rule before opening any reference labels."""
    goal = cfg["goal_m"]
    order = sorted(range(len(commands)), key=lambda i: (commands[i]["cost"], commands[i]["label"]))
    runs = {}
    for j, seed in enumerate(cfg["seeds"]):
        laws, beta = decode(
            data["weights"][j],
            data["original"][j],
            data["edited"][j],
            data["measured"],
            data["unchanged"][j],
            cfg["shrink_m"],
        )
        estimates = {}
        for arm, law in laws.items():
            minimum = law.worst(commands)
            mu, sd = minimum.moments(cfg["spread_floor_m"])
            z = (mu - goal) / sd
            winner = max(order, key=z.__getitem__)
            estimates[arm] = {
                "winner": winner,
                "z": float(z[winner]),
                "mu_m": mu.tolist(),
                "sd_m": sd.tolist(),
                "distribution": minimum,
            }
        runs[str(seed)] = {
            "arms": estimates,
            "mean_slope": [float(beta[a:b].mean()) for a, b in (c["span"] for c in commands)],
        }
    return runs


def _score(record, runs, target, goal):
    truth = target["truth_m"]
    spans = [c["span"] for c in record["commands"]]
    worst = np.array([truth[:, a:b].min() for a, b in spans])
    stable = [bool(target["unchanged"][:, a:b].all()) for a, b in spans]
    center = [float(truth[:, a].min()) for a, b in spans]
    for run in runs.values():
        for arm in run["arms"].values():
            law = arm.pop("distribution")
            arm["crps_mm"] = (law.crps(worst) * 1000).tolist()
            i = arm["winner"]
            arm["calibration_score"] = float((arm["mu_m"][i] - worst[i]) / arm["sd_m"][i])
    return {
        "parent": record["parent"],
        "n": record["n"],
        "probe": record["probe"],
        "initial_m": target["initial_m"].tolist(),
        "unchanged": stable,
        "center_m": center,
        "worst_m": worst.tolist(),
        "solvable": bool(worst.max() >= goal),
        "labels": [c["label"] for c in record["commands"]],
        "runs": runs,
    }


def read_rows(root, split, cfg):
    folder = root / split
    screen = json.loads((folder / "screen.json").read_text())
    rows = []
    for base in screen:
        if max(base["initial_m"]) >= cfg["goal_m"]:
            continue
        pid = base["parent"]
        info = json.loads((folder / f"{pid}.json").read_text())
        if (info["parent"], info["n"]) != (pid, base["n"]):
            raise ValueError("Parent metadata mismatch")
        inputs = _load(folder, info, "inputs")
        start = perf_counter()
        runs = _predict(info["commands"], inputs, cfg)
        elapsed = perf_counter() - start
        truth = _load(folder, info, "labels")
        np.testing.assert_allclose(base["initial_m"], truth["initial_m"], rtol=0, atol=1e-11)
        row = _score(info, runs, truth, cfg["goal_m"])
        row.update(
            decoder_ms=elapsed * 1000,
            offsets=info["offsets"],
            probe_actions=info["probe_actions"],
            observed_m=float(inputs["measured"].mean()),
            inputs_sha256=info["inputs_sha256"],
            labels_sha256=info["labels_sha256"],
        )
        rows.append(row)
    if len({r["parent"] for r in rows}) != len(rows) or any(
        sum(r["n"] == n for r in rows) != cfg["failures_per_size"] for n in cfg["sizes"]
    ):
        raise ValueError("Require one record per independent eligible parent and balanced sizes")
    return rows


def calibrate(rows, cfg):
    scores = defaultdict(list)
    for row in rows:
        for seed, run in row["runs"].items():
            for arm, value in run["arms"].items():
                scores[f"{row['n']}/{seed}/{arm}"].append(value["calibration_score"])
    bounds = {}
    for key, group in scores.items():
        q, rank = calibrate_conformal(group, cfg["alpha"])
        bounds[key] = {"q": max(q, 0.0), "rank": rank, "n": len(group)}
    return bounds


def _summary(values, indices):
    return {
        "mean": float(np.mean(values)),
        "ci95": np.quantile(values[indices].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def _subset(values, masks, indices):
    """Average commands inside parent, then average parents with any selected command."""
    parts = np.array([float(v[m].mean()) if m.any() else np.nan for v, m in zip(values, masks, strict=True)])
    valid = np.isfinite(parts)
    if not valid.any():
        return None
    count = valid[indices].sum(1)
    total = np.nan_to_num(parts)[indices].sum(1)
    return {
        "parents": int(valid.sum()),
        "commands": sum(int(m.sum()) for m in masks),
        "mean": float(parts[valid].mean()),
        "ci95": np.quantile(total[count > 0] / count[count > 0], [0.025, 0.975]).tolist(),
    }


def _arm_stats(rows, cfg, bounds, arm, indices):
    parents, seeds = len(rows), list(map(str, cfg["seeds"]))
    goal = cfg["goal_m"]
    shape = (parents, len(seeds))
    z = np.empty(shape)
    passed = np.empty(shape, bool)
    covered = np.empty(shape, bool)
    status = np.zeros((*shape, 3), int)
    losses, mae, unchanged = [], [], []
    for i, row in enumerate(rows):
        forecasts = [row["runs"][s]["arms"][arm] for s in seeds]
        losses.append(np.mean([p["crps_mm"] for p in forecasts], axis=0))
        mae.append(np.abs(np.array([p["mu_m"] for p in forecasts]) - row["worst_m"]).mean() * 1000)
        unchanged.append(np.asarray(row["unchanged"]))
        for j, (s, p) in enumerate(zip(seeds, forecasts, strict=True)):
            q = bounds[f"{row['n']}/{s}/{arm}"]["q"]
            win = p["winner"]
            z[i, j] = p["z"]
            covered[i, j] = p["calibration_score"] <= q
            passed[i, j] = row["worst_m"][win] >= goal
            if p["z"] >= q:
                status[i, j] = [1, row["center_m"][win] >= goal, passed[i, j]]
    by_parent = np.array([loss.mean() for loss in losses])
    quota = np.zeros(len(seeds), int)
    for n in cfg["sizes"]:
        pool = [i for i, r in enumerate(rows) if r["n"] == n]
        for j in range(len(seeds)):
            order = sorted(pool, key=lambda i, j=j: (-z[i, j], rows[i]["parent"]))
            quota[j] += passed[order[: cfg["equal_quota_per_size"]], j].sum()
    result = {
        "crps_mm": _summary(by_parent, indices),
        "mae_mm": _summary(np.asarray(mae), indices),
        "crps_by_seed_mm": [
            float(np.mean([np.mean(r["runs"][s]["arms"][arm]["crps_mm"]) for r in rows])) for s in seeds
        ],
        "unchanged_mm": _subset(losses, unchanged, indices),
        "changed_mm": _subset(losses, [~m for m in unchanged], indices),
        "coverage": float(covered.mean()),
        "decisions": _decision_summary(status, indices),
        "quota_verified": quota.tolist(),
        "raw_proposed": (z >= 0).sum(0).tolist(),
        "raw_verified": ((z >= 0) & passed).sum(0).tolist(),
    }
    return result, by_parent, status, losses


def summarize(rows, cfg, bounds):
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    arms, scores, statuses, losses = {}, {}, {}, {}
    for arm in next(iter(rows[0]["runs"].values()))["arms"]:
        arms[arm], scores[arm], statuses[arm], losses[arm] = _arm_stats(rows, cfg, bounds, arm, indices)
    pairs = [
        ("projection", "direct"),
        ("paired", "direct"),
        ("product", "direct"),
        ("unchanged", "direct"),
        ("projection", "paired"),
        ("paired", "product"),
        ("projection", "unchanged"),
    ]
    changes = {}
    unchanged = [np.asarray(r["unchanged"]) for r in rows]
    for a, b in pairs:
        delta = [x - y for x, y in zip(losses[a], losses[b], strict=True)]
        changes[f"{a}-{b}"] = {
            "crps_mm": _summary(scores[a] - scores[b], indices),
            "unchanged_mm": _subset(delta, unchanged, indices),
            "changed_mm": _subset(delta, [~m for m in unchanged], indices),
            "robust_yield_pp": _summary((statuses[a][:, :, 2] - statuses[b][:, :, 2]).mean(1) * 100, indices),
            "proposal_rate_pp": _summary(
                (statuses[a][:, :, 0] - statuses[b][:, :, 0]).mean(1) * 100, indices
            ),
        }
    primary = changes[cfg["primary"]]
    a, b = (arms[name]["decisions"]["risk"] for name in cfg["primary"].split("-"))
    return {
        "parents": len(rows),
        "commands": sum(len(r["labels"]) for r in rows),
        "solvable": sum(r["solvable"] for r in rows),
        "arms": arms,
        "paired": changes,
        "forecast_gate": primary["crps_mm"]["ci95"][1] < 0,
        "decision_gate": primary["robust_yield_pp"]["ci95"][0] > 0 and None not in (a, b) and a <= b,
        "median_decoder_ms": float(np.median([r["decoder_ms"] for r in rows])),
    }


def run(config, output, stage):
    cfg = protocol(config)
    manifest = output / "protocol.json"
    if cfg != json.loads(manifest.read_text()):
        raise ValueError("Response bank protocol mismatch")
    frozen = {
        "protocol_sha256": _digest(manifest),
        "scoring_sha256": {
            name: _digest(Path(__file__).with_name(name + ".py"))
            for name in ("response_study", "repair_calibration", "edit_manifold")
        },
    }
    bounds_file = output / "bounds.json"
    calibration_file = output / "calibration-scores.json"
    if stage == "calibrate":
        if bounds_file.exists() or (output / "evaluation").exists():
            raise FileExistsError("Calibration must be frozen before evaluation and cannot be overwritten")
        rows = read_rows(output, "calibration", cfg)
        _write(calibration_file, rows)
        bounds = calibrate(rows, cfg)
        _write(bounds_file, {**frozen, "scores_sha256": _digest(calibration_file), "bounds": bounds})
        print(f"Locked {len(bounds)} cutoffs from {len(rows)} eligible parents", flush=True)
        return
    if (output / "results.json").exists():
        raise FileExistsError(output)
    lock = json.loads(bounds_file.read_text())
    if any(lock[k] != v for k, v in frozen.items()) or _digest(calibration_file) != lock["scores_sha256"]:
        raise ValueError("Calibration, code or protocol changed")
    rows = read_rows(output, "evaluation", cfg)
    summary = summarize(rows, cfg, lock["bounds"])
    _write(output / "results.json", {"protocol": cfg, "calibration": lock, "summary": summary, "rows": rows})
    _write(output / "report-kind.json", {"kind": cfg["protocol"]})
    print(json.dumps({k: summary[k] for k in ("parents", "solvable", "forecast_gate", "decision_gate")}))
    print(summary["paired"][cfg["primary"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paired-response.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/paired-response"))
    parser.add_argument("--stage", choices=("calibrate", "evaluate"), required=True)
    args = parser.parse_args()
    run(args.config, args.output, args.stage)
