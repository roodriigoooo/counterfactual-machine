"""Fit plain and adversarial edge densities on the small-disk observation protocol."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .collision_factors import contact_windows, fit_ratio_head, ratio_grid
from .world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)


def cohort(split):
    return [
        (split["start"] + k * split["per_size"] + i, n)
        for k, n in enumerate(split["sizes"])
        for i in range(split["per_size"])
    ]


def load_config(path):
    config = json.loads(path.read_text())
    source = Path(config["source"])
    original = json.loads((source / "training.json").read_text())["config"]
    if original["prior"]["striker_mass"] is not None:
        raise ValueError("The ratio experiment requires the all-mass prior")
    parents = []
    for split in ("fit", "val", "development", "test"):
        parents.extend(pid for pid, _ in cohort(config[split]))
    if len(set(parents)) != len(parents):
        raise ValueError("Parent identities overlap across experiment splits")
    if set(config["fit"]["sizes"] + config["val"]["sizes"]) & set(config["test"]["sizes"]):
        raise ValueError("Training and final evaluation must have disjoint disk counts")
    if config["particles"] != original["abduction_budget"] or config["keep"] != original["rollout_particles"]:
        raise ValueError("Compare with the same particle and rollout budget as the frozen control")
    if len(set(config["scored_indices"])) != len(config["scored_indices"]) or not set(
        config["scored_indices"]
    ) <= set(range(1, 15)):
        raise ValueError("Score distinct, unobserved interventions")
    return {
        **config,
        "prior": original["prior"],
        "sigma": original["sigma_obs_m"],
        "mass_bounds": original["prior"]["mass"],
    }


def _examples(task):
    pid, n, cfg = task
    world, menu = generate_cascade_world(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    # Replay exactly the release IDs and observation noise used to train the
    # original graph. New features see only the measured positions.
    extra = np.random.default_rng(pid + 2200000).choice(np.arange(1, len(menu)), size=2, replace=False)
    observations = []
    for index, noise in zip((0, *extra), (1100000, 2300000, 2301000), strict=True):
        edit = menu[index]
        xy = observe_world_drop(world, truth, edit, pid + noise, cfg["sigma"])["obs_xy"]
        observations.append((edit, xy))
    windows = contact_windows(world, observations, cfg["sigma"])
    rows = []
    for (i, j), x in windows.items():
        target = np.log(truth.masses[j] / truth.masses[i])
        for first, second in [(0, None), (1, None), (2, None), (0, 1), (0, 2)]:
            pair = np.stack((x[first], x[second] if second is not None else np.zeros_like(x[first])))
            if pair.any():
                rows.append((pair, target))
    return rows


def _pack(groups, bounds):
    windows, labels = zip(*(item for group in groups for item in group))
    edges, prior = ratio_grid(bounds)
    bins = np.searchsorted(edges[1:-1], labels)
    stats = {
        "parents": len(groups),
        "parents_with_edges": sum(bool(group) for group in groups),
        "examples": len(labels),
        "prior_nll": float(-np.log(prior[bins]).mean()),
    }
    return (torch.from_numpy(np.stack(windows)), torch.from_numpy(bins)), stats


def train(config, output, workers):
    cfg = load_config(config)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "training.json").exists() or list(output.glob("seed-*/*.pt")):
        raise FileExistsError("Use a fresh directory for a new fit")
    torch.set_num_threads(1)
    started = perf_counter()
    manifest = {"config": cfg, "models": {}}
    batches = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("fit", "val"):
            tasks = [(pid, n, cfg) for pid, n in cohort(cfg[split])]
            batches[split], manifest[split] = _pack(list(pool.map(_examples, tasks)), cfg["mass_bounds"])
            print(split, manifest[split], flush=True)
    manifest["simulation_seconds"] = perf_counter() - started
    for seed in cfg["seeds"]:
        directory = output / f"seed-{seed}"
        directory.mkdir(exist_ok=True)
        for name in ("edge", "adversarial"):
            start = perf_counter()
            model, stats = fit_ratio_head(batches["fit"], batches["val"], cfg, seed, name == "adversarial")
            checkpoint = directory / f"{name}.pt"
            torch.save(model.state_dict(), checkpoint)
            stats.update(
                seconds=perf_counter() - start,
                parameters=sum(p.numel() for p in model.parameters()),
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            manifest["models"][f"{name}-{seed}"] = stats
            print(
                name, seed, {k: stats[k] for k in ("epoch", "val_nll", "parameters", "seconds")}, flush=True
            )
    (output / "training.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/collision-factors.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/collision-factors"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    train(args.config, args.output, args.workers)
