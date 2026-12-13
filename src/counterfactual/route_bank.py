"""Simulate route-conditioned repairs with a shared observation frontier.

Every prediction uses exactly the same suffix of striker measurements.
All receiver observations remain available. Only identical parameter
vectors from the same parent and seed share a numerical simulation.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_repairs import _commands, _write
from .launch_inference import infer_launch
from .launch_opportunity import identify, resolve
from .paired_response import observed_peaks, peaks, same_paths
from .predictive_weights import weight_basis
from .response_bank import _digest, _save_npz, _scene
from .route_screen import design, hashes, verify_screen
from .route_update import continue_launch
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import prior_bounds_world
from .world_smc import _latin_hypercube, rollout_world_posterior

ARM = ("grid", "nullable", "hard", "continued")


def _bank_spec(cfg):
    return {
        "settings": cfg,
        "sources": hashes(("route_bank", "route_update", "conditional_launch", "predictive_weights")),
        "arm_order": list(ARM),
    }


def packets(world, history, cfg):
    """Freeze the common observation mask before any world is drawn."""
    inf = cfg["inference"]
    prior, sigma = inf["prior"], inf["sigma"]
    windows = [identify(world, edit, xy, sigma) for edit, xy in history]
    # The short windows are strict prefixes, even on a fallback to free flight.
    stops = tuple(len(o.baseline.xy) for o in windows)
    if any(len(o.candidate.xy) > stop for o, stop in zip(windows, stops, strict=True)):
        raise ValueError("A component would reuse observations")
    grid = infer_launch(world, history, prior, sigma)
    if any(g > s for g, s in zip(grid.stops, stops, strict=True)):
        raise ValueError("Grid crosses the common frontier")
    return windows, grid, stops


def sample(world, law, settings, seed):
    """Reproduce direct factor draws with common nuisance coordinates across arms."""
    prior = settings["prior"]
    if prior["striker_mass"] is not None:
        raise ValueError("This study requires a free striker mass")
    count = settings["particles"]
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(world.n_bodies, prior)
    theta = _latin_hypercube(rng, count, lo, hi)
    theta[:, [0, 1, 3, 4]] = law.sample(rng, count)
    return theta


def _roll(world, menu, theta):
    w = np.full(len(theta), 1 / len(theta))
    return rollout_world_posterior(world, menu, theta, w, len(theta))["paths"]


def _joint_draw(world, history, edits, laws, stops, cfg, seed):
    """Map repeated worlds back to their original indices before ordering weights."""
    inf = cfg["inference"]
    k = inf["keep"]
    if not 1 <= k <= inf["particles"]:
        raise ValueError("Invalid rollout count")
    theta = np.stack([sample(world, laws[a], inf, seed) for a in ARM])
    # Use all theta coordinates without tolerance. The inverse restores
    # the original particle order before ties in the top-k are resolved.
    unique, mapping = np.unique(theta.reshape(-1, theta.shape[2]), axis=0, return_inverse=True)
    mapping = mapping.reshape(theta.shape[:2])
    observed = _roll(world, [e for e, _ in history], unique)
    measured = np.stack([xy for _, xy in history])
    selected, weights, stats = [], [], {}
    for a, ids in zip(ARM, mapping, strict=True):
        w = weight_basis(observed[ids], measured, stops, [inf["temperature"]])[:, 1]
        top = np.argsort(w)[-k:]
        selected.append(ids[top])
        weights.append(w[top] / w[top].sum())
        stats[a] = {"ess": float(1 / (w @ w)), "omitted": float(1 - w[top].sum())}
    active = np.asarray(selected)
    keep, index = np.unique(active.ravel(), return_inverse=True)
    y = _roll(world, edits, unique[keep])
    x = observed[keep, 0]
    index = index.reshape(active.shape)
    stats.update(
        observed_calls=len(unique) * len(history),
        forecast_calls=len(keep) * len(edits),
        same_hard=bool(np.array_equal(theta[2], theta[3])),
        same_nullable=bool(np.array_equal(theta[1], theta[3])),
        common_hard=len(np.intersect1d(active[2], active[3])),
        common_nullable=len(np.intersect1d(active[1], active[3])),
    )
    arrays = {
        "weights": np.asarray(weights),
        "original": peaks(x)[index],
        "edited": peaks(y)[index],
        "unchanged": same_paths(x[:, None], y, cfg["unchanged_m"])[index],
    }
    return stats, arrays


def forecasts(world, history, candidates, cfg):
    """No access to hidden materials, clean tracks or action labels."""
    if len(history) != 2 or history[0][0].kind != "none" or history[1][0].kind == "none":
        raise ValueError("Need the original observation and the diagnostic probe")
    edits, commands = _commands(world, candidates, cfg)
    if not edits or any(edit == history[1][0] for edit in edits):
        raise ValueError("Disjoint nonempty action menu required")
    start = perf_counter()
    windows, grid, stops = packets(world, history, cfg)
    flags = [o.earlier for o in windows]
    if not any(flags):
        raise ValueError("Only flagged scenes enter this study")
    inf = cfg["inference"]
    stats, banks = [], []
    for seed, scramble in zip(cfg["seeds"], cfg["scrambles"], strict=True):
        args = {"seed": scramble, "count": cfg["samples"]}
        nullable, _ = resolve(windows, inf["prior"], inf["sigma"], mode="nullable", **args)
        fitted = continue_launch(windows, inf["prior"], inf["sigma"], **args)
        laws = {"grid": grid, "nullable": nullable, "hard": fitted.hard, "continued": fitted.continued}
        seed_stats, arrays = _joint_draw(
            world, history, edits, laws, stops, cfg, world.seed + 8000000 + 100000 * seed
        )
        seed_stats.update(
            probability=fitted.probabilities.tolist(),
            patterns=fitted.routes.tolist(),
            indices=list(fitted.indices),
            fallback=fitted.fallback,
        )
        stats.append(seed_stats)
        banks.append(arrays)
    packed = {k: np.stack([entry[k] for entry in banks]) for k in banks[0]}
    packed["measured"] = observed_peaks(world, history[0][1])
    info = {
        "parent": world.seed,
        "n": world.n_bodies,
        "commands": commands,
        "probe": history[1][0].label,
        "offsets": len(edits),
        "flags": flags,
        "frontier": stops,
        "earliest": [len(o.candidate.xy) for o in windows],
        "surfaces": [o.candidate.surface.id if o.earlier else None for o in windows],
        "draw_stats": stats,
        "simulation_s": perf_counter() - start,
    }
    return info, packed, edits


def _capture(args):
    row, folder, cfg = args
    pid = row["parent"]
    obs = folder / "observations" / f"{pid}.npz"
    if _digest(obs) != row["observations_sha256"]:
        raise ValueError("Changed measurements")
    with np.load(obs, allow_pickle=False) as archive:
        xy = archive["xy"]
    if xy.shape != (2, cfg["observation_frames"], row["n"], 2):
        raise ValueError("Wrong sensor geometry")
    world, probes, candidates, hidden = _scene(pid, row["n"], cfg["inference"])
    action = next(e for e in probes if e.label == row["probe"])
    info, values, edits = forecasts(world, [(probes[0], xy[0]), (action, xy[1])], candidates, cfg)
    if info["flags"] != row["flags"]:
        raise ValueError("Inconsistent screening")
    ref = apply_world_params(world, hidden)
    original = np.stack([simulate_pymunk(ref, hz)[0] for hz in cfg["reference_hz"]])
    edited = np.stack(
        [[simulate_pymunk(apply_intervention(ref, e), hz)[0] for e in edits] for hz in cfg["reference_hz"]]
    )
    truth = {
        "initial_m": peaks(original).mean(-1),
        "truth_m": peaks(edited).mean(-1),
        "unchanged": same_paths(original[:, None], edited, cfg["unchanged_m"]),
    }
    np.testing.assert_allclose(truth["initial_m"], row["initial_m"], atol=1e-11, rtol=0)
    for name, data in (("inputs", values), ("labels", truth)):
        output = folder / name / f"{pid}.npz"
        _save_npz(output, data)
        info[name + "_sha256"] = _digest(output)
    _write(folder / f"{pid}.json", info)
    return pid


def run(cfg, output, split, workers):
    folder = output / split
    path = output / "bank.json"
    if (output / "results.json").exists() or (split == "calibration" and (output / "bounds.json").exists()):
        raise FileExistsError("Frozen split")
    if json.loads((output / "protocol.json").read_text()) != cfg:
        raise ValueError("Changed screen design")
    spec = _bank_spec(cfg)
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Changed bank settings")
    if not path.exists():
        _write(path, spec)
    if split == "evaluation" and not (output / "bounds.json").exists():
        raise ValueError("Calibrate first")
    rows = json.loads((folder / "screen.json").read_text())
    verify_screen(rows, cfg, split)
    for name in ("inputs", "labels"):
        (folder / name).mkdir(exist_ok=True)
    tasks = [(r, folder, cfg) for r in rows if r["flagged"] and not (folder / f"{r['parent']}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i, _ in enumerate(pool.map(_capture, tasks), 1):
            if i % 8 == 0 or i == len(tasks):
                print(f"{split} {i}/{len(tasks)} at {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/route-decisions.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/route-decisions"))
    parser.add_argument("--split", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(design(args.config), args.output, args.split, args.workers)
