"""Fit a convex predictive distribution from small-world intervention pairs."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_training import cohort
from .predictive_weights import basis_names, energy_gram, fit_mixture, weight_basis
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from .world_smc import rollout_world_posterior


def load_config(config):
    spec = json.loads(config.read_text())
    parent = Path(spec["directory"]) / "training.json"
    cfg = json.loads(parent.read_text())["config"]
    if not np.isclose(cfg["temperature"], 0.155) or cfg["temperature"] not in spec["bandwidths_m"]:
        raise ValueError("Include the fixed launch likelihood as a control")
    if len(set(spec["bandwidths_m"])) != len(spec["bandwidths_m"]):
        raise ValueError("Duplicate scalar controls")
    seen = set()
    for split in (cfg["fit"], cfg["val"], cfg["development"], cfg["test"], spec["test"], spec["transfer"]):
        pids = [pid for pid, _ in cohort(split)]
        if len(pids) != len(set(pids)) or set(pids) & seen:
            raise ValueError("Predictive study uses overlapping parents")
        seen.update(pids)
    for split in ("test", "transfer"):
        if set(spec[split]["sizes"]) & set(cfg["fit"]["sizes"] + cfg["val"]["sizes"]):
            raise ValueError("Reserve unseen counts")
    return {
        **spec,
        "inference": cfg,
        "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in (
                "predictive_weights",
                "predictive_training",
                "factor_inference",
                "launch_inference",
                "world_smc",
                "world_engine",
                "world_scenarios",
            )
        },
    }


def _sample(task):
    pid, n, spec = task
    cfg = spec["inference"]
    world, menu = generate_cascade_world(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    extra = np.random.default_rng(pid + 2200000).choice(np.arange(1, len(menu)), size=2, replace=False)
    edits = [menu[k] for k in extra]
    track = observe_world_drop(world, truth, menu[0], pid + 1100000, cfg["sigma"])["obs_xy"]
    observations = [(menu[0], track)]
    evidence = encode_evidence(world, observations, cfg)
    # The same two extra releases as in the small-world study supply clean labels.
    reference = apply_world_params(world, truth)
    labels = np.stack([simulate_pymunk(apply_intervention(reference, edit))[0] for edit in edits])
    grams = []
    for s in cfg["seeds"]:
        seed = pid + spec["seed_offset"] + 100000 * s
        theta, w, _ = infer_factors(world, observations, evidence, None, cfg, seed, correct=False)
        paths = rollout_world_posterior(world, [menu[0], *edits], theta, w, len(w))["paths"]
        basis = weight_basis(paths[:, :1], track[None], evidence.launch.stops, spec["bandwidths_m"])
        gram = energy_gram(paths[:, 1:], labels)
        grams.append(basis.T @ gram @ basis)
    return np.stack(grams)


def train(config, output, workers):
    spec = load_config(config)
    cfg = spec["inference"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "training.json"
    if path.exists():
        raise FileExistsError(path)
    start = perf_counter()
    records = {"config": spec, "dictionary": basis_names(spec["bandwidths_m"]), "workers": workers}
    means = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for split in ("fit", "val"):
            tasks = [(pid, n, spec) for pid, n in cohort(cfg[split])]
            total = 0
            for count, row in enumerate(pool.map(_sample, tasks), 1):
                total = total + row
                if count % 48 == 0 or count == len(tasks):
                    print(f"{split} {count}/{len(tasks)} in {perf_counter() - start:.1f} s", flush=True)
            means[split] = total / len(tasks)
            records[split] = {"parents": len(tasks), "gram_mm": means[split].tolist()}
    fit_start = perf_counter()
    models = {}
    for i, seed in enumerate(cfg["seeds"]):
        models[seed] = fit_mixture(means["fit"][i], means["val"][i], spec["bandwidths_m"], spec["ridge_mm"])
        print(seed, {k: round(v["val_mm"], 3) for k, v in models[seed].items()}, flush=True)
    records.update(
        models=models, fit_seconds=perf_counter() - fit_start, total_seconds=perf_counter() - start
    )
    with path.open("x") as f:
        json.dump(records, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/predictive-weights.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/predictive-weights"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    train(args.config, args.output, args.workers)
