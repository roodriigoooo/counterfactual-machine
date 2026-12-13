"""Small, frozen launch IS policy and a local demo with explicit verification."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_repairs import _commands
from .lazy_repair import select_lazy
from .predictive_weights import weight_basis
from .structural_repairs import make_layout, travel
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import rollout_world_posterior, select_multidof_eig_probe

KIND = "launch-repair-demo-v1"


def portable_policy(directory):
    """Extract only the settings and seed-zero cutoffs, without any evaluation labels."""
    protocol = json.loads((directory / "protocol.json").read_text())
    bounds = json.loads((directory / "bounds.json").read_text())
    needed = ("sigma", "prior", "particles", "keep", "temperature")
    return {
        "protocol": protocol["protocol"],
        "source_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("protocol.json", "bounds.json")
        },
        "inference": {key: protocol["inference"][key] for key in needed},
        **{
            key: protocol[key]
            for key in ("alpha", "tolerance", "cost_units", "spread_floor_m", "goal_m", "reference_hz")
        },
        "selected": {str(n): bounds[f"{n}/0/launch_is"]["selected"] for n in protocol["sizes"]},
        "calibration_per_size": protocol["failures_per_size"],
    }


def choose_probe(world, probes, original, policy):
    """Propose one diagnostic release before seeing any edited measurements."""
    cfg = policy["inference"]
    obs = [original]
    ev = encode_evidence(world, obs, cfg)
    theta, w, _ = infer_factors(world, obs, ev, None, cfg, world.seed + 73, correct=False)
    menu = [p for p in probes if p.kind != "none"]
    if not menu:
        raise ValueError("No eligible probe")
    simulated = rollout_world_posterior(world, menu, theta, w, len(w))
    return select_multidof_eig_probe(simulated, menu)[1]


def propose(world, candidates, observations, policy):
    """Apply the two-drop policy to nominal geometry and two noisy records only.

    Its calibrated target population is initially failing two-bumper layouts
    using the common probe. The caller owns that eligibility check.
    """
    if str(world.n_bodies) not in policy["selected"]:
        raise ValueError("No calibrated threshold for this disk count")
    if len(observations) != 2 or observations[0][0].kind != "none" or observations[1][0].kind == "none":
        raise ValueError("Expected the original release followed by a measured probe")
    if any(observations[1][0] == e for e in candidates):
        raise ValueError("The diagnostic probe cannot also be a repair")
    goal = policy["goal_m"]
    floor = policy["spread_floor_m"]
    q = policy["selected"][str(world.n_bodies)]
    edits, commands = _commands(world, candidates, policy)
    cfg = policy["inference"]
    ev = encode_evidence(world, observations, cfg)
    # Reuse the same 24 observation paths to show the forecast of the known
    # original. This column is exactly the tempered suffix likelihood.
    count = cfg["particles"]
    theta, base, _ = infer_factors(
        world, observations, ev, None, {**cfg, "keep": count}, world.seed + 8000000, correct=False
    )
    fit = rollout_world_posterior(world, [e for e, _ in observations], theta, base, count)
    weights = weight_basis(
        fit["paths"], np.stack([xy for _, xy in observations]), ev.launch.stops, [cfg["temperature"]]
    )[:, 1]
    keep = np.argsort(weights)[-cfg["keep"] :]
    w = weights[keep] / weights[keep].sum()
    base_forecast = float(w @ travel(fit["paths"][keep, 0]))
    forecast = {}

    def query(index):
        ro = rollout_world_posterior(world, [edits[index]], theta[keep], w, len(w))
        values = travel(ro["paths"][:, 0])
        forecast[index] = values
        return values

    result = select_lazy(commands, query, w, goal, floor, q)
    lower = None
    chosen = None
    if result.choice is not None:
        a, b = commands[result.choice]["span"]
        worst = np.min([forecast[i] for i in range(a, b)], axis=0)
        mean = w @ worst
        lower = float(mean - q * max(floor, np.sqrt(w @ np.square(worst - mean))))
        chosen = edits[a:b]
    details = {
        "selection": result.choice,
        "cutoff": q,
        "lower_m": lower,
        "base_forecast_m": base_forecast,
        "observed_calls": count * len(observations),
        "forecast_calls": len(w) * len(result.queried),
        "full_forecast_calls": len(w) * len(edits),
        "queried": list(result.queried),
        "ess": float(1 / (weights @ weights)),
        "omitted_mass": float(1 - weights[keep].sum()),
        "commands": [{**c, "edit": asdict(edits[c["span"][0]])} for c in commands],
        "mean_m": [float(w @ forecast[i]) if i in forecast else None for i in range(len(edits))],
    }
    return chosen, details


def trial(parent, n, policy):
    """Generate a local synthetic challenge. Reference outcomes stay outside the planner."""
    world, probes, commands = make_layout(parent, n)
    cfg = policy["inference"]
    hidden = sample_world_params(np.random.default_rng(parent + 777000), n, cfg["prior"])
    ref = apply_world_params(world, hidden)
    original = observe_world_drop(world, hidden, probes[0], parent + 1100000, cfg["sigma"])
    base = [original["clean_xy"], simulate_pymunk(ref, 3840)[0]]
    outcome = {
        "parent": parent,
        "n": n,
        "world": asdict(world),
        "policy": policy,
        "original_m": travel(np.stack(base)).tolist(),
        "original_xy": [p.tolist() for p in base],
        "observations": [original["obs_xy"].tolist()],
        "status": "not_eligible",
        "verifications": 0,
    }
    if max(outcome["original_m"]) >= policy["goal_m"]:
        return outcome
    t0 = perf_counter()
    obs = [(probes[0], original["obs_xy"])]
    probe = choose_probe(world, probes, obs[0], policy)
    t1 = perf_counter()
    measured = observe_world_drop(world, hidden, probe, parent + 3900000, cfg["sigma"])["obs_xy"]
    obs.append((probe, measured))
    t2 = perf_counter()
    chosen, details = propose(world, commands, obs, policy)
    t3 = perf_counter()
    outcome["observations"].append(measured.tolist())
    outcome.update(
        probe=asdict(probe),
        probe_calls=(len(probes) - 1) * cfg["keep"],
        decision=details,
        planning_ms=1000 * ((t1 - t0) + (t3 - t2)),
        status="abstained",
    )
    if chosen is None:
        return outcome
    values, centers = [], []
    # Only one selected command reaches the reference, with its finite
    # execution checks. Neither a retry nor any unchosen label is available.
    for rate in policy["reference_hz"]:
        paths = np.stack([simulate_pymunk(apply_intervention(ref, e), rate)[0] for e in chosen])
        values.append(travel(paths).tolist())
        centers.append(paths[0].tolist())
    worst = float(np.min(values))
    outcome.update(
        status="verified" if worst >= policy["goal_m"] else "missed",
        verifications=1,
        reference_checks=len(chosen) * len(values),
        offsets=[asdict(e) for e in chosen],
        travel_m=values,
        worst_m=worst,
        edited_xy=centers,
    )
    return outcome


def run(parent, n, output, config=Path("configs/launch-policy.json")):
    from .factor_figures import draw

    if parent < 0:
        raise ValueError("Use a nonnegative parent ID")
    torch.set_num_threads(1)
    policy = json.loads(config.read_text())
    root = output or Path(f"artifacts/repair-{parent}-{n}")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "results.json"
    marker = root / "report-kind.json"
    cached = path.exists()
    if cached:
        if not marker.exists() or json.loads(marker.read_text()).get("kind") != KIND:
            raise FileExistsError(path)
        record = json.loads(path.read_text())
        if (parent, n, policy) != (record["parent"], record["n"], record["policy"]):
            raise ValueError("Use a new output directory for another case")
    else:
        if marker.exists():
            raise FileExistsError(marker)
        record = trial(parent, n, policy)
        with path.open("x") as stream:
            json.dump(record, stream, allow_nan=False)
            stream.write("\n")
        marker.write_text(json.dumps({"kind": KIND}) + "\n")
    draw(root)
    result = {
        "parent": parent,
        "disks": n,
        "status": record["status"],
        "cached": cached,
        "original_mm": np.round(np.array(record["original_m"]) * 1000, 1).tolist(),
        "goal_mm": policy["goal_m"] * 1000,
        "verified_commands": record["verifications"],
        "figure": str(root / "repair.png"),
        "data": str(path),
    }
    if "decision" in record:
        details = record["decision"]
        result.update(
            probe=record["probe"]["label"],
            planning_ms=round(record["planning_ms"], 1),
            probe_calls=record["probe_calls"],
            observed_calls=details["observed_calls"],
            forecast_calls=details["forecast_calls"],
            full_forecast_calls=details["full_forecast_calls"],
        )
    if record["verifications"]:
        center = details["commands"][details["selection"]]["span"][0]
        result.update(
            command=record["offsets"][0],
            forecast_original_mm=round(1000 * details["base_forecast_m"], 1),
            forecast_center_mm=round(1000 * details["mean_m"][center], 1),
            forecast_gain_mm=round(1000 * (details["mean_m"][center] - details["base_forecast_m"]), 1),
            predicted_lower_mm=round(1000 * details["lower_m"], 1),
            measured_worst_mm=round(1000 * record["worst_m"], 1),
            reference_checks=record["reference_checks"],
        )
    return result
