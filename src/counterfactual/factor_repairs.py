"""One common probe, one selected repair, and independent two-clock calibration.

Each saved parent keeps predictions and reference labels separately. The selector
sees only predictions. The Cartesian sweep of reference outcomes is an offline
audit shared across every policy.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .entity_abducer import encode_world_drop, predict_world_posterior
from .factor_inference import encode_evidence, infer_factors
from .factor_study import load_models
from .factor_training import cohort
from .structural_repairs import edit_cost, make_layout, stencil, travel
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import _geometry_valid, observe_world_drop, sample_world_params
from .world_smc import (
    infer_world_gnn_smc,
    rollout_world_posterior,
    select_multidof_eig_probe,
)

RATES = (1920, 3840)
ARMS = ("graph_smc", "launch", "edge", "launch_is")


def regression_adjust(values, fitted, measured, weights, ridge):
    """Ridge-adjust each sampled edit using the same world's simulated observations.

    The regression has one covariate per observed drop. All edits and actuator
    corners share a single small linear solve. This is a predictive adjustment.
    """
    centered = fitted - weights @ fitted
    cross = centered.T * weights
    covariance = cross @ centered + ridge**2 * np.eye(fitted.shape[1])
    slopes = np.linalg.solve(covariance, cross @ (values - weights @ values))
    return np.maximum(0, values + (measured - fitted) @ slopes)


def _moments(values, weights, floor):
    mean = weights @ values
    sd = np.sqrt(weights @ (values - mean) ** 2)
    return mean, np.maximum(floor, sd)


def command_statistics(values, weights, groups, floor, goal):
    """Minimize over offsets *within* each world before computing joint moments."""
    means, spreads = _moments(values, weights, floor)
    minima = np.column_stack([values[:, a:b].min(1) for a, b in groups])
    lower_mean, lower_sd = _moments(minima, weights, floor)
    return {
        "point_mean": means.tolist(),
        "point_sd": spreads.tolist(),
        "joint_mean": lower_mean.tolist(),
        "joint_sd": lower_sd.tolist(),
        "success_mass": (weights @ (minima >= goal)).tolist(),
    }


def _commands(world, candidates, policy):
    edits, commands = [], []
    for command in candidates:
        near = stencil(command, policy["tolerance"])
        if all(_geometry_valid(apply_intervention(world, e)) for e in near):
            commands.append(
                {
                    "label": command.label,
                    "cost": edit_cost(command, policy["cost_units"]),
                    "span": [len(edits), len(edits) + len(near)],
                }
            )
            edits.extend(near)
    return edits, commands


def _init(directory, protocol):
    global CFG, OLD, MODELS, POLICY
    torch.set_num_threads(1)
    CFG, OLD, MODELS, _ = load_models(directory, protocol["seeds"])
    POLICY = protocol


def _reference(pid, n):
    world, probes, candidates = make_layout(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, CFG["prior"])
    return world, probes, candidates, truth


def _eligibility(task):
    pid, n = task
    world, _, _, truth = _reference(pid, n)
    ref = apply_world_params(world, truth)
    return {
        "parent": pid,
        "n": n,
        "initial_m": [float(travel(simulate_pymunk(ref, rate)[0])) for rate in RATES],
    }


def _screen(pool, protocol, split):
    """Keep the first fixed number of two-rate initial failures per size."""
    records = []
    target = protocol["failures_per_size"]
    for k, n in enumerate(protocol["sizes"]):
        start = protocol[f"{split}_start"] + k * protocol["screen_limit"]
        found = 0
        for offset in range(0, protocol["screen_limit"], 32):
            end = min(offset + 32, protocol["screen_limit"])
            rows = pool.map(_eligibility, [(start + j, n) for j in range(offset, end)])
            for row in rows:
                records.append(row)
                found += int(max(row["initial_m"]) < protocol["goal_m"])
                if found == target:
                    break
            if found == target:
                break
        if found != target:
            raise ValueError(f"Only {found} eligible parents of size {n}")
    return records


def _measured_excursion(world, observations):
    # Known release positions remove noise in the origin. Average adjacent
    # measurements to reduce the upward bias from maximizing noisy distances.
    origin = np.array([body.position for body in world.bodies[1:]])
    xy = np.stack([track[:, 1:] for _, track in observations])
    smoothed = (xy[:, :-2] + 2 * xy[:, 1:-1] + xy[:, 2:]) / 4
    points = np.concatenate((smoothed, xy[:, -1:]), axis=1)
    return np.linalg.norm(points - origin, axis=-1).max(1).mean(1)


def _common_probe(world, probes, obs, pid):
    evidence = encode_evidence(world, obs, CFG)
    th, w, _ = infer_factors(world, obs, evidence, None, CFG, pid + 73, correct=False)
    options = probes[1:]
    ro = rollout_world_posterior(world, options, th, w, len(w))
    return select_multidof_eig_probe(ro, options)[1]


def _forecast(arm, world, observations, evidence, graph, models, edits, seed):
    if arm == "graph_smc":
        blocks = predict_world_posterior(models["gnn"], graph)
        th, weights, ess, _ = infer_world_gnn_smc(
            world, observations, blocks, OLD["config"], CFG["temperature"], seed, CFG["prior"]
        )
    else:
        head = models["edge"] if arm == "edge" else None
        th, weights, ess = infer_factors(
            world, observations, evidence, head, CFG, seed, correct=arm == "launch_is"
        )
    ro = rollout_world_posterior(world, edits, th, weights, CFG["keep"])
    return ro, ess, float(np.sort(weights)[: -CFG["keep"]].sum())


def _parent(record):
    pid, n = record["parent"], record["n"]
    world, probes, candidates, truth = _reference(pid, n)
    edits, commands = _commands(world, candidates, POLICY)
    groups = [c["span"] for c in commands]
    sigma, floor, goal = CFG["sigma"], POLICY["spread_floor_m"], POLICY["goal_m"]

    def observe(edit, offset):
        return edit, observe_world_drop(world, truth, edit, pid + offset, sigma)["obs_xy"]

    observations = [observe(probes[0], 1100000)]
    t0 = perf_counter()
    probe = _common_probe(world, probes, observations, pid)
    probe_ms = 1000 * (perf_counter() - t0)
    observations.append(observe(probe, 3900000))
    measured = _measured_excursion(world, observations)
    t0 = perf_counter()
    evidence = encode_evidence(world, observations, CFG)
    factor_ms = 1000 * (perf_counter() - t0)
    t0 = perf_counter()
    graph = [encode_world_drop(world, edit, track, CFG["prior"]) for edit, track in observations]
    graph_ms = 1000 * (perf_counter() - t0)

    # Offline truth is consumed only by diagnostics and the later scoring pass.
    reference = apply_world_params(world, truth)
    refs = np.stack(
        [[simulate_pymunk(apply_intervention(reference, e), hz)[0] for e in edits] for hz in RATES]
    )
    predictions = {}
    for s, models in MODELS.items():
        seed = pid + 8000000 + 100000 * s
        estimates = {}
        for arm in ARMS:
            start = perf_counter()
            ro, ess, omitted = _forecast(arm, world, observations, evidence, graph, models, edits, seed)
            values = travel(ro["paths"])
            weights = ro["weights"]
            stats = command_statistics(values, weights, groups, floor, goal)
            elapsed = (graph_ms if arm == "graph_smc" else factor_ms) + 1000 * (perf_counter() - start)
            spread = np.maximum(np.sqrt(ro["path_var"]), floor)
            error = np.linalg.norm(refs - ro["mean_path"], axis=-1)
            stats.update(
                path_score=float(np.max(error / spread)),
                median_spread_m=float(np.median(spread)),
                ess=ess,
                omitted=omitted,
                forecast_ms=elapsed,
            )
            estimates[arm] = stats
            if arm == "edge":
                start = perf_counter()
                fitted = rollout_world_posterior(
                    world, [e for e, _ in observations], ro["thetas"], weights, CFG["keep"]
                )
                adjusted = regression_adjust(
                    values, travel(fitted["paths"]), measured, weights, POLICY["ridge_m"]
                )
                corrected = command_statistics(adjusted, weights, groups, floor, goal)
                corrected["forecast_ms"] = elapsed + 1000 * (perf_counter() - start)
                estimates["adjusted"] = corrected
        predictions[str(s)] = estimates
    return {
        **record,
        "probe": probe.label,
        "probe_ms": probe_ms,
        "probe_actions": len(probes) - 1,
        "measured_m": measured.tolist(),
        "commands": commands,
        "predictions": predictions,
        "truth_m": travel(refs).tolist(),
    }


def _write(path, records):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, allow_nan=False) + "\n")
    temporary.replace(path)


def _protocol(config):
    settings = json.loads(config.read_text())
    task = json.loads(Path(settings["task"]).read_text())
    directory = Path(settings["directory"])
    cfg, _, _, hashes = load_models(directory, settings["seeds"])
    size = len(settings["sizes"]) * settings["screen_limit"]
    seen = {pid for split in ("fit", "val", "development", "test") for pid, _ in cohort(cfg[split])}
    for split in ("calibration", "evaluation"):
        start = settings[f"{split}_start"]
        ids = set(range(start, start + size))
        if ids & seen:
            raise ValueError("Split overlap in repair experiment")
        seen.update(ids)
    if settings["ridge_m"] <= 0 or settings["spread_floor_m"] <= 0:
        raise ValueError("Require positive ridge and spread floor")
    return {
        **settings,
        **{k: task[k] for k in ("tolerance", "cost_units", "goal_m", "alpha")},
        "weights": hashes,
        "inference": cfg,
        "reference_hz": RATES,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in (
                "factor_repairs",
                "factor_inference",
                "launch_inference",
                "collision_factors",
                "entity_abducer",
                "world_smc",
                "world_engine",
                "world_scenarios",
                "structural_repairs",
                "repair_calibration",
            )
        },
    }


def run(config, output, workers):
    from .repair_calibration import evaluate, fit_bounds

    protocol = _protocol(config)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError("Incompatible cached repair study")
    _write(manifest, protocol)
    t0 = perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(Path(protocol["directory"]), protocol)
    ) as pool:
        samples = {}
        for split in ("calibration", "evaluation"):
            folder = output / split
            folder.mkdir(exist_ok=True)
            screen = folder / "screen.json"
            if not screen.exists():
                _write(screen, _screen(pool, protocol, split))
            records = json.loads(screen.read_text())
            tasks = [r for r in records if max(r["initial_m"]) < protocol["goal_m"]]
            pending = [r for r in tasks if not (folder / f"{r['parent']}.json").exists()]
            for i, row in enumerate(pool.map(_parent, pending), 1):
                _write(folder / f"{row['parent']}.json", row)
                if i % workers == 0 or i == len(pending):
                    print(f"{split} {i}/{len(pending)} in {perf_counter() - t0:.1f} s", flush=True)
            samples[split] = [json.loads((folder / f"{row['parent']}.json").read_text()) for row in tasks]
            if split == "calibration":
                bounds = fit_bounds(samples[split], protocol)
                _write(output / "bounds.json", bounds)
    results = evaluate(samples["evaluation"], bounds, protocol)
    results.update(
        protocol=protocol, bounds=bounds, workers=workers, last_session_seconds=perf_counter() - t0
    )
    _write(output / "results.json", results)
    _write(output / "report-kind.json", {"kind": protocol["protocol"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/factor-repairs.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/factor-repairs"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)
