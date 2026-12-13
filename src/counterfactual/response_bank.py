"""Make a compact observational/edited excursion bank for the paired response study.

Run one probe per eligible scene. A bank stores the original and all edited
responses in the same order, so alternative decoders share every simulation.
Clean outcomes are stored separately from those inputs.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_repairs import _commands, _write
from .launch_policy import choose_probe
from .paired_response import observed_peaks, peaks, same_paths
from .predictive_weights import weight_basis
from .structural_repairs import make_layout
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import rollout_world_posterior


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(config):
    cfg = json.loads(config.read_text())
    policy = json.loads(Path(cfg["policy"]).read_text())
    width = cfg["screen_limit"] * len(cfg["sizes"])
    if abs(cfg["calibration_start"] - cfg["evaluation_start"]) < width:
        raise ValueError("Overlapping parent ranges")
    if (
        len(set(cfg["seeds"])) != len(cfg["seeds"])
        or cfg["shrink_m"] <= 0
        or cfg["unchanged_m"] < 0
        or not 0 < cfg["equal_quota_per_size"] <= cfg["failures_per_size"] <= cfg["screen_limit"]
    ):
        raise ValueError("Invalid paired study design")
    shared = ("inference", "alpha", "tolerance", "cost_units", "spread_floor_m", "goal_m", "reference_hz")
    return {
        **cfg,
        **{key: policy[key] for key in shared},
        "source_sha256": {
            name: _digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "response_bank",
                "paired_response",
                "factor_repairs",
                "structural_repairs",
                "launch_policy",
                "factor_inference",
                "launch_inference",
                "collision_factors",
                "predictive_weights",
                "world_engine",
                "world_scenarios",
                "world_smc",
            )
        },
    }


def _draw(world, history, evidence, edits, policy, seed):
    cfg = policy["inference"]
    k = cfg["particles"]
    theta, base, _ = infer_factors(world, history, evidence, None, {**cfg, "keep": k}, seed, correct=False)
    fit = rollout_world_posterior(world, [e for e, _ in history], theta, base, k)["paths"]
    w = weight_basis(fit, np.stack([xy for _, xy in history]), evidence.launch.stops, [cfg["temperature"]])[
        :, 1
    ]
    keep = np.argsort(w)[-cfg["keep"] :]
    active = w[keep] / w[keep].sum()
    x = fit[keep, 0]
    y = rollout_world_posterior(world, edits, theta[keep], active, len(keep))["paths"]
    return {
        "weights": active,
        "original": peaks(x),
        "edited": peaks(y),
        "unchanged": same_paths(x[:, None], y, policy["unchanged_m"]),
        "omitted": 1.0 - w[keep].sum(),
        "ess": 1.0 / (w @ w),
    }


def _scene(pid, n, cfg):
    world, probes, commands = make_layout(pid, n)
    hidden = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    return world, probes, commands, hidden


def _screen(args):
    pid, n, cfg = args
    world, _, _, hidden = _scene(pid, n, cfg["inference"])
    ref = apply_world_params(world, hidden)
    return {
        "parent": pid,
        "n": n,
        "initial_m": [float(peaks(simulate_pymunk(ref, hz)[0]).mean()) for hz in cfg["reference_hz"]],
    }


def _inputs(world, probes, candidates, observe, policy):
    pid = world.seed
    history = [(probes[0], observe(probes[0], pid + 1100000))]
    probe = choose_probe(world, probes, history[0], policy)
    history.append((probe, observe(probe, pid + 3900000)))
    edits, commands = _commands(world, candidates, policy)
    if not edits or any(edit == probe for edit in edits):
        raise ValueError("Need nonempty disjoint prediction actions")
    evidence = encode_evidence(world, history, policy["inference"])
    start = perf_counter()
    draws = [
        _draw(world, history, evidence, edits, policy, pid + 8000000 + 100000 * s) for s in policy["seeds"]
    ]
    info = {
        "parent": pid,
        "n": world.n_bodies,
        "commands": commands,
        "probe": probe.label,
        "probe_actions": len(probes) - 1,
        "offsets": len(edits),
        "draw_seconds": perf_counter() - start,
    }
    values = {key: np.stack([draw[key] for draw in draws]) for key in draws[0]}
    values["measured"] = observed_peaks(world, history[0][1])
    return info, values, edits


def capture(pid, n, policy):
    cfg = policy["inference"]
    world, probes, candidates, hidden = _scene(pid, n, cfg)

    def observe(edit, seed):
        return observe_world_drop(world, hidden, edit, seed, cfg["sigma"])["obs_xy"]

    info, values, edits = _inputs(world, probes, candidates, observe, policy)
    ref = apply_world_params(world, hidden)
    original = np.stack([simulate_pymunk(ref, hz)[0] for hz in policy["reference_hz"]])
    edited = np.stack(
        [[simulate_pymunk(apply_intervention(ref, e), hz)[0] for e in edits] for hz in policy["reference_hz"]]
    )
    truth = {
        "initial_m": peaks(original).mean(-1),
        "truth_m": peaks(edited).mean(-1),
        "unchanged": same_paths(original[:, None], edited, policy["unchanged_m"]),
    }
    return info, values, truth


def _save_npz(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def _store(args):
    record, cfg, folder = args
    pid = record["parent"]
    info, values, truth = capture(pid, record["n"], cfg)
    np.testing.assert_allclose(truth["initial_m"], record["initial_m"], rtol=0, atol=1e-11)
    for name, data in (("inputs", values), ("labels", truth)):
        output = folder / name / f"{pid}.npz"
        _save_npz(output, data)
        info[name + "_sha256"] = _digest(output)
    _write(folder / f"{pid}.json", info)
    return pid


def _eligible(pool, cfg, split):
    records = []
    for j, n in enumerate(cfg["sizes"]):
        start = cfg[split + "_start"] + j * cfg["screen_limit"]
        count = 0
        for i in range(0, cfg["screen_limit"], 32):
            tasks = [(start + z, n, cfg) for z in range(i, min(i + 32, cfg["screen_limit"]))]
            for row in pool.map(_screen, tasks):
                records.append(row)
                count += int(max(row["initial_m"]) < cfg["goal_m"])
                if count == cfg["failures_per_size"]:
                    break
            if count == cfg["failures_per_size"]:
                break
        if count < cfg["failures_per_size"]:
            raise ValueError(f"Only {count} eligible parents with {n} disks")
    return records


def run(config, output, workers, split):
    cfg = protocol(config)
    manifest = output / "protocol.json"
    output.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Changed protocol or code. Use a new output directory.")
    if (output / "results.json").exists():
        raise FileExistsError(output)
    if split == "evaluation" and not (output / "bounds.json").exists():
        raise ValueError("Freeze the calibration cutoffs before generating evaluation outcomes")
    if not manifest.exists():
        _write(manifest, cfg)
    start = perf_counter()
    folder = output / split
    for name in ("inputs", "labels"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        screen = folder / "screen.json"
        if not screen.exists():
            _write(screen, _eligible(pool, cfg, split))
        rows = json.loads(screen.read_text())
        tasks = [
            (r, cfg, folder)
            for r in rows
            if max(r["initial_m"]) < cfg["goal_m"] and not (folder / f"{r['parent']}.json").exists()
        ]
        for i, _ in enumerate(pool.map(_store, tasks), 1):
            if i % 8 == 0 or i == len(tasks):
                print(f"{split} {i}/{len(tasks)} in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paired-response.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/paired-response"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--split", choices=("calibration", "evaluation"), required=True)
    args = parser.parse_args()
    run(args.config, args.output, args.workers, args.split)
