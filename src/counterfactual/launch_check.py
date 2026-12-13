"""Development audit of noisy-position launch inference and quadrature resolution."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .entity_abducer import _estimate_ballistic_invariants, _finite_diff_vel_acc
from .launch_inference import infer_launch
from .structural_repairs import make_layout
from .world_scenarios import observe_world_drop, sample_world_params


def _check(args):
    pid, n, cfg = args
    torch.set_num_threads(1)
    world, probes, _ = make_layout(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    target = truth.to_vector(False)[[0, 1, 3, 4]]
    history = []
    rows = []
    for j, edit in enumerate((probes[0], probes[1 + pid % (len(probes) - 1)])):
        track = observe_world_drop(world, truth, edit, pid + j + 1100000, cfg["sigma_obs_m"])["obs_xy"]
        vel, _ = _finite_diff_vel_acc(track)
        _, gravity_conf, _, drag_conf = _estimate_ballistic_invariants(track, vel, world.direction)
        history.append((edit, track))
        row = {
            "parent": pid,
            "n": n,
            "drops": len(history),
            "observed": [e.label for e, _ in history],
            "truth": target.tolist(),
            "legacy_confidence": [float(gravity_conf[0]), float(drag_conf[0])],
        }
        for resolution, counts in [("default", (64, 21, 19)), ("fine", (128, 41, 37))]:
            if resolution == "fine" and pid % 4:
                continue
            start = perf_counter()
            posterior = infer_launch(world, history, cfg["prior"], cfg["sigma_obs_m"], counts=counts)
            elapsed = perf_counter() - start
            draws = posterior.sample(np.random.default_rng(pid), 4096)
            row[resolution] = {
                "counts": counts,
                "ms": elapsed * 1000,
                "surfaces": posterior.impacts,
                "stops": posterior.stops,
                "fallback": posterior.fallback,
                "mean": draws.mean(0).tolist(),
                "interval": np.quantile(draws, [0.05, 0.95], axis=0).tolist(),
            }
        rows.append(row)
    return rows


def _summary(rows):
    error = np.array([np.subtract(row["default"]["mean"], row["truth"]) for row in rows])
    bounds = np.array([row["default"]["interval"] for row in rows])
    true = np.array([r["truth"] for r in rows])
    shifts = np.array([np.subtract(r["default"]["mean"], r["fine"]["mean"]) for r in rows if "fine" in r])
    return {
        "parents": len(rows),
        "mae": np.mean(abs(error), 0).tolist(),
        "p95_abs_error": np.quantile(abs(error), 0.95, axis=0).tolist(),
        "coverage90": np.mean((bounds[:, 0] <= true) & (true <= bounds[:, 1]), 0).tolist(),
        "legacy_nonzero": np.count_nonzero([r["legacy_confidence"] for r in rows], axis=0).tolist(),
        "resolution_parents": len(shifts),
        "mean_abs_change": np.mean(abs(shifts), 0).tolist(),
        "median_ms": float(np.median([r["default"]["ms"] for r in rows])),
        "fallbacks": sum(r["default"]["fallback"] for r in rows),
    }


def run(config, output, workers):
    cfg = json.loads(config.read_text())
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    tasks = [(510000 + 1000 * n + i, n, cfg) for n in range(2, 7) for i in range(50)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for pair in pool.map(_check, tasks) for r in pair]
    summary = {m: _summary([r for r in rows if r["drops"] == m]) for m in (1, 2)}
    result = {
        "fields": ["gravity_scale", "drag", "striker_restitution", "striker_friction"],
        "sigma_obs_m": cfg["sigma_obs_m"],
        "prior": cfg["prior"],
        "workers": workers,
        "summary": summary,
        "rows": rows,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"launch-check-v1"}\n')
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/structural-full-mass.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/launch-check"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)
