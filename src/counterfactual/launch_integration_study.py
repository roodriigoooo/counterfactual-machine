"""Calibration and cost of discrete versus continuous launch integration rules."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .conditional_launch import _design, conditional_launch
from .launch_inference import _basis, _free, _impact, flight_window, infer_launch
from .structural_repairs import make_layout
from .world_scenarios import observe_world_drop, sample_world_params

FIELDS = ("gravity_scale", "air_drag", "restitution", "friction")
SEEDS = (73101, 73102, 73103)


def _inversion_error(world, edit, drop, target, sigma):
    """Check the model at the true parameters, independently of posterior fitting."""
    f = flight_window(world, edit, drop["obs_xy"], sigma)
    g, d, e, mu = target
    ticks = 32 * np.arange(len(f.xy))
    path = _free(f, ticks, g, d, 1920)
    valid = True
    if f.surface is not None:
        tick, normal, tan, incoming, free, slip, ok = _impact(f, np.array([g]), np.array([d]), 1920)
        valid = bool(ok[0])
        jn = -free - e * f.surface.material.restitution * incoming
        jt = np.minimum(abs(slip) / 3, f.surface.material.friction * mu * np.maximum(jn, 0))
        gain, _ = _basis(np.maximum(0, ticks - tick), d, 1920)
        path += gain[:, None] * (jn * normal - jt * np.sign(slip) * tan)
    error = np.linalg.norm(path - drop["clean_xy"][: len(path), 0], axis=-1)
    return {
        "valid": valid,
        "frames": len(path),
        "max_mm": float(error.max(initial=0) * 1000),
        "surface": f.surface.id if f.surface else None,
    }


def crps(samples, truth):
    """Exact marginal CRPS of an equally weighted empirical law in O(D log D)."""
    count = len(samples)
    coefficients = 2 * np.arange(count) + 1 - count
    return abs(samples - truth).mean(axis=0) - coefficients @ np.sort(samples, axis=0) / count**2


def _score(posterior, elapsed_ms, truth, pid, spans, numerical):
    draws = posterior.sample(np.random.default_rng(pid), 4096)
    mean = draws.mean(0)
    lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
    loss = crps(draws, truth) / spans
    record = {
        "mean": mean.tolist(),
        "interval": [lo.tolist(), hi.tolist()],
        "crps": loss.tolist(),
        "abs_error": abs(mean - truth).tolist(),
        "covered": ((lo <= truth) & (hi >= truth)).astype(int).tolist(),
        "width": (hi - lo).tolist(),
        "ms": elapsed_ms,
        "retained": len(posterior.weights),
        "fallback": posterior.fallback,
    }
    if numerical is not None:
        record["quantile_gap"] = (np.mean(abs(np.sort(draws, axis=0) - numerical), 0) / spans).tolist()
    return record


def _parent(args):
    pid, n, split, cfg = args
    world, probes, _ = make_layout(pid, n)
    prior = cfg["prior"]
    sigma = cfg["sigma"]
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, prior)
    y = truth.to_vector(False)[[0, 1, 3, 4]]
    spans = np.array([np.ptp(prior[k]) for k in FIELDS])
    history = []
    rows = []
    for j, edit in enumerate((probes[0], probes[1 + pid % (len(probes) - 1)])):
        obs = observe_world_drop(world, truth, edit, pid + j + 1100000, sigma)
        history.append((edit, obs["obs_xy"]))
        # The exact state and clean positions enter only this separate audit.
        audit = _inversion_error(world, edit, obs, y, sigma)
        numerical = None
        if pid % 4 == 0:
            ref = conditional_launch(world, history, prior, sigma, count=16384, seed=83717)
            numerical = np.sort(ref.sample(np.random.default_rng(pid), 16384), axis=0)[1::4]
        methods = {"grid": [(0, 0)]}
        seeds = SEEDS if split == "test" else SEEDS[:1]
        for label in ("random", "uniform_drag", "sobol"):
            methods[label] = [(seed, 1024) for seed in seeds]
        if split == "development":
            for count in (256, 512, 2048, 4096):
                methods[f"sobol{count}"] = [(SEEDS[0], count)]
        runs = {}
        for label in np.random.default_rng(pid + j + 8300000).permutation(list(methods)):
            trials = []
            for seed, count in methods[label]:
                t0 = perf_counter()
                if label == "grid":
                    posterior = infer_launch(world, history, prior, sigma)
                else:
                    design = "sobol" if label.startswith("sobol") else label
                    posterior = conditional_launch(
                        world, history, prior, sigma, seed=seed, count=count, design=design
                    )
                trials.append(_score(posterior, (perf_counter() - t0) * 1000, y, pid, spans, numerical))
            runs[str(label)] = trials
        rows.append(
            {
                "parent": pid,
                "n": n,
                "drops": j + 1,
                "truth": y.tolist(),
                "audit": audit,
                "observed": [e.label for e, _ in history],
                "runs": runs,
            }
        )
    return rows


def _summary(rows):
    def array(arm, key):
        return np.stack(
            [
                np.mean([r[key] for r in row["runs"][arm]], axis=0)
                for row in rows
                if key in row["runs"][arm][0]
            ]
        )

    means = {}
    for arm in sorted(rows[0]["runs"]):
        means[arm] = {
            k: array(arm, k).mean(0).tolist()
            for k in ("crps", "abs_error", "covered", "width", "quantile_gap")
        }
        means[arm].update(
            median_ms=float(np.median(array(arm, "ms"))),
            median_terms=float(np.median(array(arm, "retained"))),
            mean_crps=float(array(arm, "crps").mean()),
        )
    rng = np.random.default_rng(5485)
    sizes = np.array([r["n"] for r in rows])
    subsets = [np.flatnonzero(sizes == n) for n in sorted(set(sizes))]
    indices = np.column_stack([rng.choice(group, (5000, len(group))) for group in subsets])
    paired = {}
    for arm in ("grid", "random", "uniform_drag"):
        d = array("sobol", "crps").mean(1) - array(arm, "crps").mean(1)
        paired[f"sobol-{arm}"] = {
            "mean": float(d.mean()),
            "ci95": np.quantile(d[indices].mean(1), [0.025, 0.975]).tolist(),
        }
    return {
        "parents": len(rows),
        "reference_parents": len(array("grid", "quantile_gap")),
        "methods": means,
        "paired": paired,
    }


def _init():
    torch.set_num_threads(1)
    for seed in SEEDS:
        _design(1024, seed)


def run(config, output, workers, split):
    settings = json.loads(config.read_text())
    cfg = {"prior": settings["prior"], "sigma": settings["sigma_obs_m"]}
    destination = output / split
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "results.json").exists():
        raise FileExistsError(destination)
    tasks = (
        [(510000 + 1000 * n + i, n, split, cfg) for n in range(2, 7) for i in range(50)]
        if split == "development"
        else [(590000 + (n - 2) * 120 + i, n, split, cfg) for n in range(2, 7) for i in range(120)]
    )
    rows = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        for i, item in enumerate(pool.map(_parent, tasks), 1):
            rows.extend(item)
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} in {perf_counter() - start:.2f} s", flush=True)
    groups = {m: _summary([r for r in rows if r["drops"] == m]) for m in (1, 2)}
    data = {
        "split": split,
        "fields": FIELDS,
        "config": cfg,
        "summary": groups,
        "rows": rows,
        "workers": workers,
        "seeds": SEEDS if split == "test" else SEEDS[:1],
        "source_sha256": {
            key: hashlib.sha256(Path(__file__).with_name(key + ".py").read_bytes()).hexdigest()
            for key in (
                "launch_integration_study",
                "conditional_launch",
                "launch_inference",
                "world_engine",
                "world_scenarios",
                "structural_repairs",
            )
        },
    }
    (destination / "results.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    (destination / "report-kind.json").write_text('{"kind":"launch-integration-v1"}\n')
    for m, group in groups.items():
        for arm, v in group["methods"].items():
            print(m, arm, round(v["median_ms"], 3), round(v["mean_crps"], 6), np.round(v["covered"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/structural-full-mass.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/launch-integration"))
    parser.add_argument("--split", choices=("development", "test"), default="development")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.config, args.output, args.workers, args.split)
