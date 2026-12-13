"""Match every selected rank forecast against its exact full-menu record."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .factor_repairs import _write
from .lazy_ranks import optimistic, search
from .lazy_repair import score_bound
from .rank_study import _records
from .receiver_sensor import filter_peaks
from .repair_calibration import _stratified_draws
from .response_bank import _digest
from .response_ranks import encode
from .response_study import _summary
from .route_screen import hashes


def check(commands, data, cfg, matrix, j, cutoff, reference):
    goal = cfg["goal_m"]
    measured = filter_peaks(
        data["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
    )
    optimum = reference["winner"] if reference["z"] >= cutoff else None
    entry = {"winner": optimum, "cutoff": cutoff}
    for dual, method in ((False, "mean"), (True, "dual")):
        start = perf_counter()

        def read(i):
            return data["edited"][j, :, i], data["unchanged"][j, :, i]

        found = search(
            commands,
            read,
            data["weights"][j],
            data["original"][j],
            measured,
            matrix,
            goal=goal,
            floor=cfg["spread_floor_m"],
            threshold=cutoff,
            shrink_m=cfg["shrink_m"],
            drift_m=cfg["drift_m"],
            dual=dual,
        )
        elapsed = perf_counter() - start
        if found.choice != optimum:
            raise AssertionError((method, found, optimum))
        if optimum is not None:
            np.testing.assert_allclose(found.score, reference["z"], atol=1e-11, rtol=0)
            stats = found.law.moments(cfg["spread_floor_m"])
            np.testing.assert_allclose(
                [s.item() for s in stats],
                [reference[k][optimum] for k in ("mu_m", "sd_m")],
                atol=1e-12,
                rtol=0,
            )
        if len(found.queried) != len(set(found.queried)):
            raise AssertionError("Duplicate forecast request")
        entry[method] = {"offsets": found.queried, "completed": found.finished, "replay_ms": 1000 * elapsed}
    return entry


def example(record, info, data, cfg, matrix):
    """First seed-zero rejection after at least one corner, before the last.

    Reconstruct later steps only to illustrate the certificate. The stopping
    decision is already fixed and this selection does not inspect truth.
    """
    cutoff = record["cutoff"]
    measured = filter_peaks(
        data["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
    )
    for command in info["commands"]:
        a, b = command["span"]
        used = sum(a <= j < b for j in record["dual"]["offsets"])
        if not 1 < used < b - a:
            continue
        steps = []
        for end in range(a + 1, b + 1):
            rep = encode(
                [{"span": (0, end - a)}],
                data["weights"][0],
                data["original"][0],
                data["edited"][0, :, a:end],
                measured,
                data["unchanged"][0, :, a:end],
                shrink_m=cfg["shrink_m"],
                drift_m=cfg["drift_m"],
            )
            final = rep.predict(matrix)
            mean, sd = final.moments(cfg["spread_floor_m"])
            x, p = optimistic(rep, 0, matrix)
            upper = score_bound(x - cfg["goal_m"], p, cfg["spread_floor_m"])
            steps.append(
                {
                    "score": float((mean[0] - cfg["goal_m"]) / sd[0]),
                    "positive_upper": max(0, upper),
                    "law": [final.x[0].tolist(), final.p[0].tolist()],
                    "envelope": [x.tolist(), p.tolist()],
                }
            )
        if steps[used - 1]["positive_upper"] < cutoff:
            return {
                "steps": steps,
                "used": used,
                "parent": info["parent"],
                "cutoff": cutoff,
                "label": command["label"],
            }
    return None


def audit(root, output, split):
    path = root / ("calibration-scores.json" if split == "calibration" else "results.json")
    source = json.loads(path.read_text())
    lock = json.loads((root / "bounds.json").read_text())
    cfg = json.loads((root / "protocol.json").read_text())
    model = json.loads((root / "training.json").read_text())
    if (
        _digest(root / "training.json") != lock["training_sha256"]
        or _digest(root / "protocol.json") != lock["protocol_sha256"]
        or _digest(root / "calibration-scores.json") != lock["scores_sha256"]
    ):
        raise ValueError("Archive changed since calibration")
    if split == "evaluation" and source["calibration"] != lock:
        raise ValueError("Evaluation uses another set of cutoffs")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output)
    matrix = np.asarray(model["models"]["conditional"]["coefficient"])
    rows, case_study = [], None
    saved = source if split == "calibration" else source["rows"]
    for (case, info, inputs), recorded in zip(_records(root, cfg, split), saved, strict=True):
        if info["inputs_sha256"] != recorded["inputs_sha256"] or case["parent"] != recorded["parent"]:
            raise ValueError("Archive alignment changed")
        runs = []
        for j, s in enumerate(cfg["seeds"]):
            bound = lock["bounds"][f"{case['n']}/{s}/conditional"]["q"]
            prediction = recorded["runs"][str(s)]["arms"]["conditional"]
            runs.append(check(info["commands"], inputs, cfg, matrix, j, bound, prediction))
        if case_study is None:
            case_study = example(runs[0], info, inputs, cfg, matrix)
        rows.append(
            {
                "parent": info["parent"],
                "n": info["n"],
                "total": info["offsets"],
                "centers": len(info["commands"]),
                "runs": runs,
            }
        )
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    runs = [entry for r in rows for entry in r["runs"]]
    total = sum(r["total"] * len(r["runs"]) for r in rows)
    taken = {name: sum(len(e[name]["offsets"]) for e in runs) for name in ("mean", "dual")}
    saved = np.array([np.mean([1 - len(e["dual"]["offsets"]) / r["total"] for e in r["runs"]]) for r in rows])
    timing = [e["dual"]["replay_ms"] for e in runs]
    summary = {
        "parents": len(rows),
        "matches": 2 * len(runs),
        "decisions": len(runs),
        "accepted": sum(e["winner"] is not None for e in runs),
        "offsets": {"full": total, **taken},
        "worlds_per_offset": cfg["inference"]["keep"],
        "parent_fraction_skipped": _summary(saved, indices),
        "replay_median_p95_ms": np.quantile(timing, [0.5, 0.95]).tolist(),
    }
    record = {
        "study_sha256": _digest(path),
        "source_sha256": hashes(("lazy_ranks", "lazy_repair", "rank_search_audit", "response_ranks")),
        "split": split,
        "summary": summary,
        "example": case_study,
        "rows": rows,
    }
    _write(output / "results.json", record)
    _write(output / "report-kind.json", {"kind": "rank-search-audit-v1"})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rank-search-audit"))
    parser.add_argument("--split", choices=("calibration", "evaluation"), default="evaluation")
    args = parser.parse_args()
    audit(args.source, args.output, args.split)
