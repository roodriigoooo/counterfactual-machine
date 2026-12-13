"""Validate two within-offset search certificates against frozen exhaustive forecasts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .factor_repairs import _write
from .rank_study import _records
from .receiver_sensor import filter_peaks
from .repair_calibration import _stratified_draws
from .response_bank import _digest
from .response_study import _summary
from .route_screen import hashes
from .sparse_ranks import partial_bound, partial_envelope, search

METHODS = ("cantelli", "cone")


def illustrate(inputs, cfg, matrix, info, runs, measured):
    """First seed-zero center stopped earlier by the cone with 2 to K-1 worlds read.

    Counterfactual later queries illustrate how the upper bounds evolve.
    They are already cached in the exhaustive bank and are never used online.
    """
    w = inputs["weights"][0]
    w = w / w.sum()
    goal, floor = cfg["goal_m"], cfg["spread_floor_m"]
    for i, c in enumerate(info["commands"]):
        a, b = c["span"]
        n, m = (sum(j == a for j, _ in runs[method]["queried"]) for method in METHODS)
        if not (2 <= m < n):
            continue
        x, y = inputs["original"][0], inputs["edited"][0, :, a:b]
        same = inputs["unchanged"][0, :, a:b]
        seen = np.zeros(y.shape[:2], bool)
        steps = []
        for k in np.argsort(-w, kind="stable"):
            seen[k, 0] = True
            upper, mass = partial_envelope(
                w, x, measured, y, same, seen, matrix, cfg["shrink_m"], cfg["drift_m"]
            )
            finite = np.isfinite(upper)
            item = {
                "weight": float(w[k]),
                "unknown": float(mass[~finite].sum()),
                "known_m": upper[finite].tolist(),
                "mass": mass[finite].tolist(),
            }
            for method in METHODS:
                bound = partial_bound(upper - goal, mass, floor, cantelli=method == "cantelli")
                item[method] = max(0, bound) if bound < np.inf else None
            steps.append(item)
        if steps[m - 1]["cone"] < runs["cutoff"]:
            return {
                "parent": info["parent"],
                "cutoff": runs["cutoff"],
                "label": c["label"],
                "used": m,
                "cantelli_used": n,
                "steps": steps,
                "predicted_m": runs["mu_m"][i],
                "sd_m": runs["sd_m"][i],
            }
    return None


def validate(inputs, commands, cfg, matrix, j, reference, existing, measured):
    w = inputs["weights"][j]
    y, same = inputs["edited"][j], inputs["unchanged"][j]
    q = existing["cutoff"]
    winner = reference["winner"] if reference["z"] >= q else None
    if existing["winner"] != winner:
        raise ValueError("Mismatched archived winner")
    result = {"winner": winner, "cutoff": q, "offset_calls": len(existing["dual"]["offsets"]) * len(w)}
    for method in METHODS:
        start = perf_counter()
        found = search(
            commands,
            lambda a, k: (y[k, a], same[k, a]),
            w,
            inputs["original"][j],
            measured,
            matrix,
            goal=cfg["goal_m"],
            floor=cfg["spread_floor_m"],
            threshold=q,
            shrink_m=cfg["shrink_m"],
            drift_m=cfg["drift_m"],
            cantelli=method == "cantelli",
        )
        elapsed = 1000 * (perf_counter() - start)
        if found.choice != winner or len(set(found.queried)) != len(found.queried):
            raise ArithmeticError("Mismatch or repeated query")
        if winner is not None:
            np.testing.assert_allclose(found.score, reference["z"], rtol=0, atol=1e-10)
            mu, sd = found.law.moments(cfg["spread_floor_m"])
            np.testing.assert_allclose(
                [mu[0], sd[0]], [reference["mu_m"][winner], reference["sd_m"][winner]], rtol=0, atol=1e-12
            )
        result[method] = {"queried": found.queried, "completed": found.finished, "replay_ms": elapsed}
    return result


def summarize(rows, draws):
    indices = _stratified_draws(rows, draws)
    runs = [s for r in rows for s in r["runs"]]
    offset = np.array([[s["offset_calls"] for s in r["runs"]] for r in rows])
    full = np.array([r["full"] for r in rows])[:, None] * np.ones_like(offset)
    summary = {
        "parents": len(rows),
        "decisions": len(runs),
        "accepted": sum(s["winner"] is not None for s in runs),
        "full": int(full.sum()),
        "offset": int(offset.sum()),
    }
    for key in METHODS:
        paths = np.array([[len(s[key]["queried"]) for s in r["runs"]] for r in rows])
        summary[key] = {
            "calls": int(paths.sum()),
            "calls_median_p95": np.quantile(paths, [0.5, 0.95]).tolist(),
            "replay_median_p95_ms": np.quantile([s[key]["replay_ms"] for s in runs], [0.5, 0.95]).tolist(),
            "fraction_saved": _summary(1 - (paths / full).mean(1), indices),
            "versus_offset": _summary(1 - (paths / offset).mean(1), indices),
            "better_same_worse": [int(f(paths, offset).sum()) for f in (np.less, np.equal, np.greater)],
        }
    return summary


def audit(source, existing, output, split):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("results.json", "report-kind.json")):
        raise FileExistsError(output)
    path = source / ("calibration-scores.json" if split == "calibration" else "results.json")
    data = json.loads(path.read_text())
    checked = json.loads((existing / "results.json").read_text())
    model = json.loads((source / "training.json").read_text())
    bounds = json.loads((source / "bounds.json").read_text())
    if (
        checked["study_sha256"] != _digest(path)
        or checked["split"] != split
        or bounds["training_sha256"] != _digest(source / "training.json")
        or bounds["scores_sha256"] != _digest(source / "calibration-scores.json")
        or bounds["protocol_sha256"] != _digest(source / "protocol.json")
        or (split == "evaluation" and data["calibration"] != bounds)
    ):
        raise ValueError("Mismatched study or cutoff")
    cfg = model["bank"]
    saved = data if split == "calibration" else data["rows"]
    matrix = np.asarray(model["models"]["conditional"]["coefficient"])
    rows, example = [], None
    for (_, info, inputs), row, prior in zip(
        _records(source, cfg, split), saved, checked["rows"], strict=True
    ):
        if info["inputs_sha256"] != row["inputs_sha256"] or not (
            info["parent"] == row["parent"] == prior["parent"]
        ):
            raise ValueError("Mismatched parent inputs")
        measured = filter_peaks(
            inputs["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
        )
        runs = []
        for j, s in enumerate(cfg["seeds"]):
            reference = row["runs"][str(s)]["arms"]["conditional"]
            check = prior["runs"][j]
            if check["cutoff"] != bounds["bounds"][f"{row['n']}/{s}/conditional"]["q"]:
                raise ValueError("Cutoff mismatch")
            entry = validate(inputs, info["commands"], cfg, matrix, j, reference, check, measured)
            if example is None and j == s == 0:
                example = illustrate(
                    inputs,
                    cfg,
                    matrix,
                    info,
                    dict(entry, mu_m=reference["mu_m"], sd_m=reference["sd_m"]),
                    measured,
                )
            runs.append(entry)
        rows.append(
            {
                "parent": row["parent"],
                "n": row["n"],
                "full": prior["total"] * len(inputs["weights"][0]),
                "runs": runs,
            }
        )
    stats = summarize(rows, cfg["bootstrap_draws"])
    record = {
        "split": split,
        "study_sha256": _digest(path),
        "audit_sha256": _digest(existing / "results.json"),
        "source_sha256": hashes(
            ("sparse_ranks", "sparse_audit", "lazy_ranks", "lazy_repair", "response_ranks", "paired_response")
        ),
        "goal_m": cfg["goal_m"],
        "summary": stats,
        "example": example,
        "rows": rows,
    }
    _write(output / "results.json", record)
    _write(output / "report-kind.json", {"kind": "sparse-audit-v1"})
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--existing", type=Path, default=Path("artifacts/rank-search-audit"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/sparse-audit"))
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="evaluation")
    args = parser.parse_args()
    audit(args.source, args.existing, args.output, args.split)
