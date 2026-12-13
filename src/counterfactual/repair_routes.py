"""Replay selected commands and localize the first incorrect disk-pair contact.

The stored selector fixes the command and the two observations. Hidden parameters
enter only the reference and the explicitly labelled substitution diagnostics.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
)
from .structural_repairs import make_layout, select, travel
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import (
    infer_world_gnn_smc,
    infer_world_prior_is,
    rollout_world_posterior,
)


def route(pairs):
    """Order first contacts, treating tied contacts as a single unordered set."""
    at_tick = defaultdict(list)
    for (i, j), tick in pairs.items():
        at_tick[tick].append(f"{i}-{j}")
    return tuple("+".join(sorted(at_tick[tick])) for tick in sorted(at_tick))


def first_difference(actual, predicted):
    for k in range(max(len(actual), len(predicted))):
        observed = actual[k] if k < len(actual) else None
        expected = predicted[k] if k < len(predicted) else None
        if observed != expected:
            return {"index": k, "actual": observed, "predicted": expected}
    return None


def contact_summary(rollout, truth, goal):
    """Conditional travel by route and timing diagnostics on the same command."""
    weights = rollout["weights"]
    values = travel(rollout["paths"][:, 0])
    pairs = rollout["pairs_list"]
    reference = route(truth)
    groups = defaultdict(list)
    for i, events in enumerate(pairs):
        groups[route(events)].append(i)
    routes = []
    for key, indices in groups.items():
        w = weights[indices]
        if not w.sum():
            continue
        routes.append(
            {
                "pairs": key,
                "weight": float(w.sum()),
                "travel_mm": float(1000 * (w @ values[indices]) / w.sum()),
                "first_difference": first_difference(reference, key),
            }
        )
    routes.sort(key=lambda r: (-r["weight"], r["pairs"]))
    match = np.array([route(p)[:1] == reference[:1] for p in pairs])
    times = np.array([min(p.values(), default=0) for p in pairs])
    # Count mistiming only for real contacts, independently of downstream order.
    delay = abs(times - min(truth.values(), default=0))
    return {
        "mean_mm": float(1000 * (weights @ values)),
        "success_probability": float(weights @ (values >= goal)),
        "same_first": float(weights @ match),
        "same_first_late_or_early": float(weights @ (match & (delay > 32) & bool(truth))),
        "same_order": float(sum(r["weight"] for r in routes if r["pairs"] == reference)),
        "routes": routes,
    }


def _replay(row, chosen, model, cfg, policy, tau_prior):
    pid, n = row["seed"], row["n"]
    world, probes, commands = make_layout(pid, n)
    command = next(e for e in commands if e.label == chosen["label"])
    probe = next(e for e in probes if e.label == row["probe"])
    params = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    obs = []
    for edit, offset in [(probes[0], 1100000), (probe, 3900000)]:
        noisy = observe_world_drop(world, params, edit, pid + offset, cfg["sigma_obs_m"])
        obs.append((edit, noisy["obs_xy"]))
    blocks = predict_world_posterior(model, [encode_world_drop(world, e, x, cfg["prior"]) for e, x in obs])
    graph, w, ess, _ = infer_world_gnn_smc(world, obs, blocks, cfg, policy["tau"], pid + 74, cfg["prior"])
    blind, prior_w, _ = infer_world_prior_is(world, obs, cfg, tau_prior, pid + 74, cfg["prior"])
    keep, goal = cfg["rollout_particles"], policy["goal_m"]
    truth = apply_intervention(apply_world_params(world, params), command)
    paths, contacts = zip(*(simulate_pymunk(truth, hz) for hz in (1920, 3840)))
    centers = travel(np.stack(paths))
    np.testing.assert_allclose(centers, np.array(chosen["truth_m"])[:, 0], atol=1e-9, rtol=0)

    def score(particles, weights, count=keep):
        ro = rollout_world_posterior(world, [command], particles, weights, count)
        return contact_summary(ro, contacts[0], goal)

    frozen = score(graph, w)
    np.testing.assert_allclose(frozen["mean_mm"], 1000 * chosen["mean_m"][0], atol=1e-5, rtol=0)
    # Keep the original joint weights fixed. These are sensitivity checks, not
    # alternative posteriors. A global rescaling of all masses is immaterial.
    exact = params.to_vector(fix_striker_mass=False)
    replacements = {
        "environment": [0, 1],
        "striker_material": [3, 4],
        "launch_block": [0, 1, 3, 4],
        "mass_ratios": list(range(2, len(exact), 3)),
        "receiver_material": [k for k in range(5, len(exact)) if k % 3 != 2],
        "all": list(range(len(exact))),
    }
    restored = {}
    for name, columns in replacements.items():
        changed = graph.copy()
        changed[:, columns] = exact[columns]
        summary = score(changed, w)
        restored[name] = {k: summary[k] for k in ("mean_mm", "same_first", "same_order")}
    return {
        "parent": pid,
        "n": n,
        "command": command.label,
        "probe": probe.label,
        "outcome": "center_failure"
        if centers.min() < goal
        else "corner_failure"
        if np.min(chosen["truth_m"]) < goal
        else "robust",
        "reference_mm": (1000 * centers).tolist(),
        "reference_order": [route(p) for p in contacts],
        "reference_ticks": [{f"{i}-{j}": t for (i, j), t in p.items()} for p in contacts],
        "ess": ess,
        "omitted_mass": float(np.sort(w)[:-keep].sum()),
        "graph": frozen,
        "graph_uncompressed": score(graph, w, len(w)),
        "prior_is": score(blind, prior_w),
        "restored": restored,
    }


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    frozen = json.loads(source.read_text())
    policy = frozen["config"]
    model_dir = Path(policy["model_dir"])
    study = json.loads((model_dir / "results.json").read_text())
    cfg = study["config"]
    checkpoint = model_dir / f"seed-{policy['model_seed']}/entity_abducer.pt"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != frozen["model_sha256"]:
        raise ValueError("Checkpoint differs from the policy that selected these edits")
    torch.set_num_threads(1)
    model = EntityEventGraphAbducer.from_config(cfg)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    rows = []
    for group in frozen["by_n"].values():
        for row in group["evaluation"]:
            if max(row["initial_travel_m"]) >= policy["goal_m"]:
                continue
            chosen = select(row, policy["goal_m"], "nominal")
            if chosen is not None:
                rows.append(_replay(row, chosen, model, cfg, policy, study["calibrated_taus"]["prior_is"]))
    failures = [r for r in rows if r["outcome"] == "center_failure"]
    differences = [r["graph"]["routes"][0]["first_difference"] for r in failures]
    summary = {
        "selected": len(rows),
        "failed_centers": len(failures),
        "first_wrong": sum(d is not None and d["index"] == 0 for d in differences),
        "later_wrong": sum(d is not None and d["index"] > 0 for d in differences),
        "matching_order": differences.count(None),
        "changed_order_across_rates": sum(a != b for r in failures for a, b in [r["reference_order"]]),
    }
    result = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "model_sha256": frozen["model_sha256"],
        "goal_m": policy["goal_m"],
        "taus": study["calibrated_taus"],
        "summary": summary,
        "rows": rows,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"repair-routes-v1"}\n')
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("artifacts/structural-full-mass-repairs/results.json")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/repair-routes"))
    args = parser.parse_args()
    run(args.source, args.output)
