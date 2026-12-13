"""Evaluate one common predictive weight vector over all unseen edits in each world."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_study import _forecast_scores, load_models
from .factor_training import cohort
from .predictive_training import load_config
from .predictive_weights import energy_gram, weight_basis
from .structural_repairs import make_layout, travel
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import (
    _geometry_valid,
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from .world_smc import rollout_world_posterior

BANKS = (("launch", 8), ("launch", 4), ("launch", 24), ("edge", 8), ("momentum", 8))
CONTRASTS = [
    ("launch8_stack", "launch8_scalar"),
    ("launch8_stack", "launch8_temperatures"),
    ("launch8_stack", "launch8_equal"),
    ("launch8_stack", "launch8_uniform"),
    ("launch8_stack", "launch24_fixed"),
    ("launch4_stack", "launch4_fixed"),
    ("launch4_stack", "launch8_stack"),
    ("launch24_stack", "launch24_fixed"),
    ("launch24_stack", "launch8_stack"),
    ("edge8_stack", "edge8_uniform"),
    ("edge8_stack", "launch8_stack"),
    ("momentum8_stack", "launch8_stack"),
    ("edge8_stack", "momentum8_stack"),
    ("edge8_stack", "launch24_fixed"),
]


def _init(manifest):
    global SPEC, CFG, HEADS, MODELS
    torch.set_num_threads(1)
    SPEC = manifest["config"]
    CFG, _, HEADS, _ = load_models(Path(SPEC["directory"]))
    MODELS = manifest["models"]


def _scene(pid, n, split):
    if split == "test":
        world, menu = generate_cascade_world(pid, n)
        return world, menu[:1], [menu[j] for j in CFG["scored_indices"]]
    world, probes, candidates = make_layout(pid, n)
    rng = np.random.default_rng(2600000 + pid)
    probe = probes[int(rng.integers(1, len(probes)))]
    edits = [e for e in candidates if _geometry_valid(apply_intervention(world, e))]
    if not edits or probe in edits:
        raise ValueError("An eligible unobserved edit is required")
    return world, [probes[0], probe], edits


def _score(ro, weights, reference, fine, pairs):
    # Score each predictive law on its actual support, including the finite
    # particle diagonal. No risk estimate is used to reweight any prediction.
    mean = np.einsum("i,ietnd->etnd", weights, ro["paths"])
    weighted = {
        "mean_target_disp": weights @ travel(ro["paths"]),
        "mean_path": mean,
        "weights": weights,
        "pairs_list": ro["pairs_list"],
    }
    return {
        **_forecast_scores(weighted, reference, pairs),
        "energy_mm": float(weights @ energy_gram(ro["paths"], reference) @ weights),
        "energy_3840_mm": float(weights @ energy_gram(ro["paths"], fine) @ weights),
        "rmse_3840_mm": float(1000 * np.sqrt(np.square(mean - fine).sum(-1).mean())),
        "kept_ess": float(1 / (weights @ weights)),
    }


def _bank(kind, k, world, obs, evidence, edits, s, seed, overhead_ms):
    """Replay observations once. Reuse forecast paths only for identical particles."""
    head = {"launch": None, "edge": HEADS[s]["edge"], "momentum": "momentum"}[kind]
    start = perf_counter()
    theta, base, _ = infer_factors(world, obs, evidence, head, {**CFG, "keep": k}, seed, correct=False)
    sampled = perf_counter()
    observed = rollout_world_posterior(world, [e for e, _ in obs], theta, base, k)["paths"]
    before_basis = perf_counter()
    basis = weight_basis(observed, np.stack([x for _, x in obs]), evidence.launch.stops, SPEC["bandwidths_m"])
    methods = MODELS[str(s)]
    rules = {key: basis @ value["coefficients"] for key, value in methods.items()}
    rules["equal"] = basis.mean(axis=1)
    elapsed = perf_counter()
    if k > CFG["keep"]:
        rules = {key: rules[key] for key in ("fixed", "stack")}
    elif k != CFG["keep"] or kind != "launch":
        rules = {key: rules[key] for key in ("uniform", "fixed", "stack")}
    # Direct forecasts have no observed simulation cost. Fixed and learned
    # comparisons are charged the same feature extraction for this audit.
    calls = min(k, CFG["keep"]) * len(edits)
    shared = None
    for key, w in rules.items():
        inference_ms = overhead_ms + 1000 * ((sampled if key == "uniform" else elapsed) - start)
        if shared is None or k > CFG["keep"]:
            t0 = perf_counter()
            shared = rollout_world_posterior(world, edits, theta, w, CFG["keep"])
            forecast_ms = 1000 * (perf_counter() - t0)
        kept = shared["weights"] if k > CFG["keep"] else w
        info = {
            "ess": float(1 / (w @ w)),
            "omitted_mass": float(np.sort(w)[: -CFG["keep"]].sum()),
            "observed_calls": 0 if key == "uniform" else len(obs) * k,
            "forecast_calls": calls,
            "inference_ms": inference_ms,
            "weight_ms": 0 if key == "uniform" else 1000 * (elapsed - before_basis),
            "total_ms": inference_ms + forecast_ms,
        }
        yield f"{kind}{k}_{key}", shared, kept, info


def _parent(task):
    pid, n, split = task
    world, probes, edits = _scene(pid, n, split)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, CFG["prior"])
    observations = [
        (e, observe_world_drop(world, truth, e, pid + offset, CFG["sigma"])["obs_xy"])
        for e, offset in zip(probes, (1100000, 3900000))
    ]
    t0 = perf_counter()
    evidence = encode_evidence(world, observations, CFG)
    ms = 1000 * (perf_counter() - t0)
    ref = apply_world_params(world, truth)
    paths, pairs = zip(*(simulate_pymunk(apply_intervention(ref, e)) for e in edits))
    reference = np.stack(paths)
    fine = np.stack([simulate_pymunk(apply_intervention(ref, e), 3840)[0] for e in edits])
    runs = {}
    for s in CFG["seeds"]:
        seed = pid + SPEC["seed_offset"] + 100000 * s
        values = {}
        for kind, k in BANKS:
            for name, ro, w, info in _bank(kind, k, world, observations, evidence, edits, s, seed, ms):
                values[name] = {**info, **_score(ro, w, reference, fine, pairs)}
        runs[str(s)] = values
    return {
        "parent": pid,
        "n": n,
        "observations": [e.label for e in probes],
        "edits": [e.label for e in edits],
        "runs": runs,
    }


def summarize(rows, draws):
    """Paired bootstrap stratified by body count, with seeds kept inside each parent."""
    rng = np.random.default_rng(38106)
    counts = np.array([r["n"] for r in rows])
    groups = [np.flatnonzero(counts == n) for n in sorted(set(counts))]
    boot = np.column_stack([rng.choice(g, (draws, len(g))) for g in groups])

    def estimate(x):
        v = x.mean(axis=1)
        return {
            "mean": float(v.mean()),
            "per_seed": x.mean(axis=0).tolist(),
            "ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
            "median": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)),
        }

    values = {
        arm: {
            key: np.array([[trial[arm][key] for trial in row["runs"].values()] for row in rows])
            for key in metrics
        }
        for arm, metrics in next(iter(rows[0]["runs"].values())).items()
    }
    return {
        "arms": {a: {key: estimate(x) for key, x in metrics.items()} for a, metrics in values.items()},
        "paired": {
            f"{a}-{b}": {
                key: estimate(values[a][key] - values[b][key])
                for key in (
                    "energy_mm",
                    "rmse_mm",
                    "travel_mae_mm",
                    "first_brier",
                    "energy_3840_mm",
                    "rmse_3840_mm",
                )
            }
            for a, b in CONTRASTS
        },
    }


def _write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def run(directory, config, workers, split):
    training = directory / "training.json"
    manifest = json.loads(training.read_text())
    spec = load_config(config)
    if spec != manifest["config"]:
        raise ValueError("Training configuration or source changed since fitting")
    _, _, _, hashes = load_models(Path(spec["directory"]))
    protocol = {
        **spec,
        "split": split,
        "training_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
        "weights_sha256": hashes,
        "study_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in ("predictive_study", "factor_study", "collision_factors", "structural_repairs")
        },
    }
    output = directory / split
    cache = output / "parents"
    cache.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    previous = output / "protocol.json"
    if previous.exists() and json.loads(previous.read_text()) != protocol:
        raise ValueError("Changed study configuration")
    _write(previous, protocol)
    start = perf_counter()
    tasks = [(i, n, split) for i, n in cohort(spec[split])]
    pending = [t for t in tasks if not (cache / f"{t[0]}.json").exists()]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(manifest,)) as pool:
        for i, row in enumerate(pool.map(_parent, pending), 1):
            _write(cache / f"{row['parent']}.json", row)
            if i % 12 == 0 or i == len(pending):
                print(f"{split} {i}/{len(pending)} in {perf_counter() - start:.1f} s", flush=True)
    rows = [json.loads((cache / f"{t[0]}.json").read_text()) for t in tasks]
    summary = summarize(rows, spec["inference"]["bootstrap_draws"])
    _write(
        output / "results.json",
        {
            "protocol": protocol,
            "summary": summary,
            "models": manifest["models"],
            "dictionary": manifest["dictionary"],
            "rows": rows,
            "workers": workers,
            "last_session_seconds": perf_counter() - start,
        },
    )
    _write(output / "report-kind.json", {"kind": spec["protocol"]})
    for arm, metrics in summary["arms"].items():
        print(arm, *(round(metrics[k]["mean"], 3) for k in ("energy_mm", "rmse_mm", "travel_mae_mm")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/predictive-weights.json"))
    parser.add_argument("--directory", type=Path, default=Path("artifacts/predictive-weights"))
    parser.add_argument("--split", choices=("test", "transfer"), default="test")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.config, args.workers, args.split)
