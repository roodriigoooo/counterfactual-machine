"""Matched unseen-intervention forecasts with and without learned collision factors."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .collision_factors import (
    RatioHead,
    edge_potentials,
    momentum_potentials,
    ratio_grid,
)
from .entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
)
from .factor_inference import encode_evidence, infer_factors
from .factor_training import cohort
from .relay_probability import estimate
from .structural_repairs import travel
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from .world_smc import (
    infer_world_gnn_amortized,
    infer_world_gnn_smc,
    infer_world_prior_is,
    rollout_world_posterior,
)

DIRECT = ("gnn", "launch", "momentum", "edge", "adversarial")
CORRECTED = ("prior_is", "graph_smc", "launch_is", "edge_is", "adversarial_is")


def load_models(directory, seeds=None):
    manifest = json.loads((directory / "training.json").read_text())
    cfg = manifest["config"]
    study = json.loads((Path(cfg["source"]) / "results.json").read_text())
    models, hashes = {}, {}
    for seed in cfg["seeds"] if seeds is None else seeds:
        models[seed] = {}
        for kind in ("gnn", "edge", "adversarial"):
            if kind == "gnn":
                model = EntityEventGraphAbducer.from_config(study["config"])
                path = Path(cfg["source"]) / f"seed-{seed}" / "entity_abducer.pt"
            else:
                model = RatioHead(cfg["mass_bounds"], cfg["hidden"])
                path = directory / f"seed-{seed}" / f"{kind}.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[f"{kind}-{seed}"] = digest
            if kind != "gnn" and digest != manifest["models"][f"{kind}-{seed}"]["sha256"]:
                raise ValueError(f"Unexpected weights for {path}")
            model.load_state_dict(torch.load(path, weights_only=True))
            models[seed][kind] = model.eval()
    return cfg, study, models, hashes


def _init(directory):
    global CFG, ORIGINAL, MODELS
    torch.set_num_threads(1)
    CFG, ORIGINAL, MODELS, _ = load_models(directory)


def _ratio_scores(theta, weights, truth, observed_pairs):
    """CRPS and central interval coverage on log mass contrasts, before compression."""
    i, j = np.triu_indices(len(truth.masses), 1)
    mass = theta[:, 2::3]
    z = np.log(mass[:, j] / mass[:, i])
    target = np.log(np.take(truth.masses, j) / np.take(truth.masses, i))
    score = weights @ np.abs(z - target) - 0.5 * np.einsum(
        "i,j,ijk->k", weights, weights, np.abs(z[:, None] - z[None, :])
    )
    order = np.argsort(z, axis=0)
    cdf = np.cumsum(weights[order], axis=0)
    intervals = np.array(
        [z[order[(cdf < p).sum(0), np.arange(len(i))], np.arange(len(i))] for p in (0.05, 0.95)]
    )
    hit = (intervals[0] <= target) & (target <= intervals[1])
    seen = np.array([(a, b) in observed_pairs for a, b in zip(i, j, strict=True)])
    out = {}
    for label, mask in [("contact", seen), ("unseen", ~seen)]:
        if mask.any():
            out[f"{label}_crps"] = float(score[mask].mean())
            out[f"{label}_coverage"] = float(hit[mask].mean())
            out[f"{label}_width"] = float((intervals[1] - intervals[0])[mask].mean())
    return out


def first_pair(pairs):
    if not pairs:
        return ()
    tick = min(pairs.values())
    return tuple(sorted(pair for pair, time in pairs.items() if time == tick))


def _forecast_scores(rollout, references, actual_contacts):
    error = np.square(rollout["mean_path"] - references).sum(-1)
    discrepancy = np.abs(rollout["mean_target_disp"] - travel(references))
    brier = []
    for k, pairs in enumerate(actual_contacts):
        probabilities = defaultdict(float)
        for weight, predicted in zip(
            rollout["weights"], rollout["pairs_list"][k :: len(actual_contacts)], strict=True
        ):
            probabilities[first_pair(predicted)] += float(weight)
        brier.append(1 - 2 * probabilities[first_pair(pairs)] + sum(x * x for x in probabilities.values()))
    return {
        "rmse_mm": float(1000 * np.sqrt(error.mean())),
        "receiver_rmse_mm": float(1000 * np.sqrt(error[:, :, 1:].mean())),
        "travel_mae_mm": float(1000 * discrepancy.mean()),
        "first_brier": float(np.mean(brier)),
    }


def _draw(arm, seed, world, obs, blocks, evidence, heads):
    config = ORIGINAL["config"]
    args = config, CFG["temperature"], seed, CFG["prior"]
    if arm == "gnn":
        return infer_world_gnn_amortized(world, blocks, config, seed, CFG["prior"])
    if arm == "prior_is":
        return infer_world_prior_is(world, obs, *args)
    if arm == "graph_smc":
        return infer_world_gnn_smc(world, obs, blocks, *args)[:3]
    kind = arm.removesuffix("_is")
    head = {"launch": None, "momentum": "momentum", **heads}[kind]
    return infer_factors(world, obs, evidence, head, CFG, seed, correct=arm.endswith("_is"))


def _local_scores(evidence, heads, truth, observed):
    """Assess the edge head on true contacting pairs, using prior for undetected edges."""
    edges, base = ratio_grid(CFG["mass_bounds"])
    scores = {}
    for name in ("prior", "momentum", "edge", "adversarial"):
        if name == "momentum":
            predictions = momentum_potentials(evidence.windows, CFG["mass_bounds"], CFG["sigma"])
        else:
            predictions = {} if name == "prior" else edge_potentials(heads[name], evidence.windows)
        nll = []
        for i, j in observed:
            log_ratio = np.log(truth.masses[j] / truth.masses[i])
            idx = np.searchsorted(edges[1:-1], log_ratio)
            nll.append(-np.log(predictions.get((i, j), base)[idx]))
        if nll:
            scores[name] = float(np.mean(nll))
    return scores


def _parent(task):
    pid, n = task
    world, menu = generate_cascade_world(pid, n)
    params = sample_world_params(np.random.default_rng(pid + 777000), n, CFG["prior"])
    original = observe_world_drop(world, params, menu[0], pid + 1100000, CFG["sigma"])
    obs = [(menu[0], original["obs_xy"])]
    edits = [menu[k] for k in CFG["scored_indices"]]
    ref = apply_world_params(world, params)
    paths, contacts = zip(*(simulate_pymunk(apply_intervention(ref, e)) for e in edits))
    paths = np.stack(paths)
    fine, fine_contacts = zip(*(simulate_pymunk(apply_intervention(ref, e), 3840) for e in edits))
    fine = np.stack(fine)
    start = perf_counter()
    evidence = encode_evidence(world, obs, CFG)
    encoder_ms = 1000 * (perf_counter() - start)
    start = perf_counter()
    graph = encode_world_drop(world, menu[0], original["obs_xy"], CFG["prior"])
    graph_ms = 1000 * (perf_counter() - start)
    seen = set(original["first_pairs"])
    out = {
        "parent": pid,
        "n": n,
        "actions": [e.label for e in edits],
        "true_contacts": len(seen),
        "detected": len(evidence.windows),
        "matched": len(seen & evidence.windows.keys()),
        "launch_ms": encoder_ms,
        "impact": evidence.launch.impacts[0],
        "fallback": evidence.launch.fallback,
        "reference_shift_mm": float(1000 * np.sqrt(np.square(paths - fine).sum(-1).mean())),
        "first_pair_changes": sum(
            first_pair(a) != first_pair(b) for a, b in zip(contacts, fine_contacts, strict=True)
        ),
        "runs": {},
    }
    for s, heads in MODELS.items():
        seed = pid + 7000000 + 100000 * s
        start = perf_counter()
        blocks = predict_world_posterior(heads["gnn"], [graph])
        graph_encode_ms = graph_ms + 1000 * (perf_counter() - start)
        runs = {}
        for arm in (*DIRECT, *CORRECTED):
            overhead = (
                graph_encode_ms if arm in ("gnn", "graph_smc") else 0.0 if arm == "prior_is" else encoder_ms
            )
            start = perf_counter()
            theta, weights, ess = _draw(arm, seed, world, obs, blocks, evidence, heads)
            inference_ms = overhead + 1000 * (perf_counter() - start)
            start = perf_counter()
            ro = rollout_world_posterior(world, edits, theta, weights, CFG["keep"])
            rollout_ms = 1000 * (perf_counter() - start)
            runs[arm] = {
                "inference_ms": inference_ms,
                "total_ms": inference_ms + rollout_ms,
                "ess": ess,
                "omitted_mass": float(np.sort(weights)[: -CFG["keep"]].sum()),
                "rmse_3840_mm": float(1000 * np.sqrt(np.square(ro["mean_path"] - fine).sum(-1).mean())),
                **_forecast_scores(ro, paths, contacts),
                **_ratio_scores(theta, weights, params, seen),
            }
            if arm == "prior_is":
                # Only tau changes. The same top particles and trajectory array
                # are valid because a positive power preserves their ordering.
                reference_tau = ORIGINAL["calibrated_taus"]["prior_is"]
                full = weights ** ((CFG["temperature"] / reference_tau) ** 2)
                full /= full.sum()
                kept = full[np.argsort(weights)[-CFG["keep"] :]]
                kept /= kept.sum()
                recalculated = {
                    **ro,
                    "weights": kept,
                    "mean_path": np.einsum("p,petnd->etnd", kept, ro["paths"]),
                    "mean_target_disp": kept @ travel(ro["paths"]),
                }
                runs["prior_published_tau"] = _forecast_scores(recalculated, paths, contacts)
                runs["prior_published_tau"]["rmse_3840_mm"] = float(
                    1000 * np.sqrt(np.square(recalculated["mean_path"] - fine).sum(-1).mean())
                )
        out["runs"][str(s)] = {"arms": runs, "local_nll": _local_scores(evidence, heads, params, seen)}
    return out


def metric_vector(rows, arm, key):
    """Keep all fixed seeds and all paired interventions inside a parent."""
    return np.array(
        [
            np.mean([r["arms"][arm][key] for r in row["runs"].values()])
            for row in rows
            if all(key in r["arms"][arm] for r in row["runs"].values())
        ]
    )


def summarize(rows, draws):
    seeds = list(rows[0]["runs"])
    arms = list(rows[0]["runs"][seeds[0]]["arms"])
    group = {}
    for arm in arms:
        records = [r["arms"][arm] for row in rows for r in row["runs"].values()]
        metrics = sorted(set().union(*(r.keys() for r in records)))
        summary = {}
        for key in metrics:
            values = metric_vector(rows, arm, key)
            summary[key] = {
                **estimate(values, draws=draws),
                "median": float(np.median(values)),
                "p95": float(np.quantile(values, 0.95)),
                "per_seed": [
                    float(
                        np.mean(
                            [
                                row["runs"][s]["arms"][arm][key]
                                for row in rows
                                if key in row["runs"][s]["arms"][arm]
                            ]
                        )
                    )
                    for s in seeds
                ],
            }
        group[arm] = summary
    paired = {}
    for a, b in [
        ("launch", "gnn"),
        ("edge", "launch"),
        ("adversarial", "edge"),
        ("momentum", "launch"),
        ("edge", "momentum"),
        ("launch_is", "edge"),
        ("edge", "prior_is"),
        ("edge", "graph_smc"),
        ("edge", "prior_published_tau"),
        ("launch_is", "prior_is"),
        ("launch_is", "graph_smc"),
        ("launch_is", "prior_published_tau"),
        ("edge_is", "launch_is"),
        ("adversarial_is", "edge_is"),
        ("edge_is", "edge"),
        ("edge_is", "prior_is"),
        ("edge_is", "graph_smc"),
        ("edge_is", "prior_published_tau"),
    ]:
        paired[f"{a}-{b}"] = {}
        for key in group[a].keys() & group[b].keys():
            paired[f"{a}-{b}"][key] = estimate(
                metric_vector(rows, a, key) - metric_vector(rows, b, key), draws=draws
            )
    local = {}
    for row in rows:
        for key in row["runs"][seeds[0]]["local_nll"]:
            local.setdefault(key, []).append(np.mean([r["local_nll"][key] for r in row["runs"].values()]))
    local_contrasts = {
        f"{a}-{b}": estimate(np.subtract(local[a], local[b]), draws=draws)
        for a, b in [("edge", "prior"), ("edge", "momentum"), ("adversarial", "edge")]
        if a in local and b in local
    }
    return {
        "parents": len(rows),
        "arms": group,
        "paired": paired,
        "edge_nll": {key: estimate(val, draws=draws) for key, val in local.items()},
        "edge_nll_paired": local_contrasts,
    }


def run(directory, split, workers):
    cfg, study, models, hashes = load_models(directory)
    output = directory / split
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    cache = output / "parents"
    cache.mkdir(parents=True, exist_ok=True)
    tasks = cohort(cfg[split])
    metadata = {
        "config": cfg,
        "split": split,
        "weights": hashes,
        "original_tau": study["calibrated_taus"]["prior_is"],
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
            for name in (
                "launch_inference",
                "collision_factors",
                "factor_inference",
                "factor_study",
                "world_engine",
                "world_scenarios",
                "world_smc",
                "entity_abducer",
                "factor_training",
                "structural_repairs",
                "relay_probability",
            )
        },
        "parameters": {
            key: sum(p.numel() for p in model.parameters())
            for key, model in next(iter(models.values())).items()
        },
        "calls": {
            key: {
                "nominal": int(key in ("gnn", "graph_smc")),
                "observed": cfg["particles"] if key in CORRECTED else 0,
                "forecast": cfg["keep"] * len(cfg["scored_indices"]),
            }
            for key in (*DIRECT, *CORRECTED)
        },
    }
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Cannot mix different protocols or checkpoints")
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    pending = [task for task in tasks if not (cache / f"{task[0]}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(directory,)) as pool:
        for i, row in enumerate(pool.map(_parent, pending), 1):
            tmp = cache / f"{row['parent']}.tmp"
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(tmp.with_suffix(".json"))
            if i % workers == 0 or i == len(pending):
                print(f"{split} {i}/{len(pending)} in {perf_counter() - start:.1f} s", flush=True)
    rows = [json.loads((cache / f"{pid}.json").read_text()) for pid, _ in tasks]
    summary = summarize(rows, cfg["bootstrap_draws"])
    result = {
        **metadata,
        "summary": summary,
        "rows": rows,
        "workers": workers,
        "last_session": {"parents": len(pending), "seconds": perf_counter() - start},
    }
    (output / "results.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"collision-factors-v1"}\n')
    for arm, scores in summary["arms"].items():
        print(arm, {k: round(scores[k]["mean"], 4) for k in ("rmse_mm", "receiver_rmse_mm", "first_brier")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/collision-factors"))
    parser.add_argument("--split", choices=("development", "test"), default="development")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.directory, args.split, args.workers)
