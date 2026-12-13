"""An optional local multi-disk repair with a calibrated, learned rank decoder."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_repairs import _commands, _write
from .launch_policy import choose_probe
from .lazy_ranks import checked_matrix
from .lazy_ranks import search as search_offsets
from .paired_response import observed_peaks, peaks, same_paths
from .predictive_weights import weight_basis
from .receiver_sensor import filter_peaks
from .response_bank import _digest, _scene
from .response_ranks import encode
from .sparse_ranks import search as search_worlds
from .world_engine import (
    Intervention,
    WorldParams,
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)
from .world_scenarios import observe_world_drop
from .world_smc import rollout_world_posterior

KIND = "ranked-repair-v2"
SETTINGS = (
    "inference",
    "goal_m",
    "spread_floor_m",
    "reference_hz",
    "alpha",
    "tolerance",
    "cost_units",
    "shrink_m",
    "drift_m",
    "unchanged_m",
    "observation_frames",
    "null_family_alpha",
)


def export(root):
    """Only the fitted affine map, fixed settings and seed-zero cutoffs travel with the CLI."""
    path = root / "training.json"
    trained = json.loads(path.read_text())
    cfg = trained["bank"]
    bounds = json.loads((root / "bounds.json").read_text())
    provenance = {f: _digest(root / f) for f in ("protocol.json", "training.json", "bounds.json")}
    if (
        cfg["protocol"] != "response-ranks-v1"
        or 0 not in cfg["seeds"]
        or bounds["training_sha256"] != provenance["training.json"]
        or bounds["protocol_sha256"] != provenance["protocol.json"]
        or cfg != json.loads((root / "protocol.json").read_text())
        or bounds["scores_sha256"] != _digest(root / "calibration-scores.json")
    ):
        raise ValueError("Need the matched calibration and rank model")
    coefficient = checked_matrix(trained["models"]["conditional"]["coefficient"])
    return {
        "protocol": cfg["protocol"],
        "source_sha256": provenance,
        **{key: cfg[key] for key in SETTINGS},
        "coefficient": coefficient.tolist(),
        "cutoffs": {str(n): bounds["bounds"][f"{n}/0/conditional"]["q"] for n in cfg["sizes"]},
        "calibration_per_size": cfg["failures_per_size"],
    }


def _fit_worlds(world, observations, policy, seed):
    inf = policy["inference"]
    ev = encode_evidence(world, observations, inf)
    count = inf["particles"]
    draw_seed = world.seed + 8000000 + 100000 * seed
    theta, base, _ = infer_factors(
        world, observations, ev, None, {**inf, "keep": count}, draw_seed, correct=False
    )
    observed = rollout_world_posterior(world, [e for e, _ in observations], theta, base, count)["paths"]
    weights = weight_basis(
        observed, np.stack([xy for _, xy in observations]), ev.launch.stops, [inf["temperature"]]
    )[:, 1]
    keep = np.argsort(weights)[-inf["keep"] :]
    return (
        theta[keep],
        weights[keep] / weights[keep].sum(),
        observed[keep, 0],
        {
            "ess": float(1 / (weights @ weights)),
            "omitted_mass": float(1 - weights[keep].sum()),
        },
    )


@dataclass(frozen=True)
class ForecastInputs:
    """Nominal actions, compressed world draws and original-release predictions."""

    edits: list[Intervention]
    commands: list[dict]
    theta: np.ndarray
    weights: np.ndarray
    original: np.ndarray
    raw: np.ndarray
    measured: np.ndarray
    details: dict


def prepare(world, candidates, observations, policy, *, seed=0):
    """Share the exact same observations and draws between search strategies."""
    if str(world.n_bodies) not in policy["cutoffs"]:
        raise ValueError("No matched calibration for this disk count")
    if len(observations) != 2 or observations[0][0].kind != "none" or observations[1][0].kind == "none":
        raise ValueError("Require an original and one disjoint probe")
    if any(
        xy.shape != (policy["observation_frames"], world.n_bodies, 2) or not np.isfinite(xy).all()
        for _, xy in observations
    ):
        raise ValueError("Measurements do not match the known sensor")
    edits, commands = _commands(world, candidates, policy)
    # Labels are for display only. Compare the resulting physical states.
    probe_world = apply_intervention(world, observations[1][0])
    if probe_world == world or any(apply_intervention(world, e) == probe_world for e in edits):
        raise ValueError("A probe must differ from the original and all scored offsets")
    theta, w, original, details = _fit_worlds(world, observations, policy, seed)
    raw = observed_peaks(world, observations[0][1])
    measured = filter_peaks(
        raw, policy["observation_frames"], policy["inference"]["sigma"], policy["null_family_alpha"]
    )
    return ForecastInputs(edits, commands, theta, w, original, raw, measured, details)


def propose(world, candidates, observations, policy):
    """Receive the same nominal geometry, one original and one noisy probe as the baseline."""
    return decide(world, prepare(world, candidates, observations, policy), policy)


def decide(world, data, policy, *, whole_offset=False):
    """Evaluate just the world/offset pairs required to certify this choice."""
    edits, commands, theta, w = data.edits, data.commands, data.theta, data.weights
    original, measured, raw = data.original, data.measured, data.raw
    details = data.details.copy()
    x = peaks(original)
    predicted = np.full((len(w), len(edits), x.shape[-1]), np.nan)
    stable = np.zeros_like(predicted, dtype=bool)

    def column(i):
        path = rollout_world_posterior(world, [edits[i]], theta, w, len(w))["paths"][:, 0]
        predicted[:, i] = peaks(path)
        stable[:, i] = same_paths(original, path, policy["unchanged_m"])
        return predicted[:, i], stable[:, i]

    n = world.n_bodies
    params = [WorldParams.from_vector(v, n, world.bodies[0].mass) for v in theta]
    geometry = {}

    def single(i, k):
        if i not in geometry:
            geometry[i] = apply_intervention(world, edits[i])
        path = simulate_adaptive(apply_world_params(geometry[i], params[k]), hz=1920, record_events=False)[0]
        predicted[k, i] = peaks(path)
        stable[k, i] = same_paths(original[k], path, policy["unchanged_m"])
        return predicted[k, i], stable[k, i]

    goal, floor, q = policy["goal_m"], policy["spread_floor_m"], policy["cutoffs"][str(n)]
    matrix = checked_matrix(policy["coefficient"])
    search = search_offsets if whole_offset else search_worlds
    outcome = search(
        commands,
        column if whole_offset else single,
        w,
        x,
        measured,
        matrix,
        goal=goal,
        floor=floor,
        threshold=q,
        shrink_m=policy["shrink_m"],
        drift_m=policy["drift_m"],
    )
    pairs = [(i, k) for i in outcome.queried for k in range(len(w))] if whole_offset else outcome.queried
    details.update(
        selection=outcome.choice,
        cutoff=q,
        queried=list(dict.fromkeys(i for i, _ in pairs)),
        queried_pairs=pairs,
        completed=outcome.finished,
        observed_calls=2 * policy["inference"]["particles"],
        forecast_calls=len(pairs),
        full_forecast_calls=len(w) * len(edits),
        raw_peaks_m=raw.tolist(),
        filtered_peaks_m=measured.tolist(),
        commands=[{**c, "edit": asdict(edits[c["span"][0]])} for c in commands],
        center_upper=[v if np.isfinite(v) else None for v in outcome.center_bound],
    )
    if outcome.choice is None:
        return None, details
    a, b = commands[outcome.choice]["span"]
    rep = encode(
        [{"span": [0, b - a]}],
        w,
        x,
        predicted[:, a:b],
        measured,
        stable[:, a:b],
        shrink_m=policy["shrink_m"],
        drift_m=policy["drift_m"],
    )
    mean, sd = outcome.law.moments(floor)
    details.update(
        lower_m=float(mean[0] - q * sd[0]),
        score=outcome.score,
        predicted_worst_m=float(mean[0]),
        raw_pass_mass=float(outcome.law.survival(goal)[0]),
        support_m=outcome.law.x[0].tolist(),
        mass=outcome.law.p[0].tolist(),
        direct_m=rep.direct[0].tolist(),
        projection_m=rep.projection[0].tolist(),
        weights=w.tolist(),
        ranks=(rep.context[0] @ matrix).tolist(),
        context=rep.context[0, 1:].tolist(),
    )
    return edits[a:b], details


def trial(parent, n, policy):
    """Use the reference for enrollment, observation and a single possible verification."""
    inf = policy["inference"]
    world, probes, commands, hidden = _scene(parent, n, inf)
    ref = apply_world_params(world, hidden)
    original = observe_world_drop(world, hidden, probes[0], parent + 1100000, inf["sigma"])
    base = np.stack((original["clean_xy"], simulate_pymunk(ref, 3840)[0]))
    measured = peaks(base).mean(-1)
    record = {
        "parent": parent,
        "n": n,
        "policy": policy,
        "world": asdict(world),
        "original_xy": base.tolist(),
        "original_m": measured.tolist(),
        "verifications": 0,
        "status": "not_eligible",
    }
    if measured.max() >= policy["goal_m"]:
        return record
    start = perf_counter()
    history = [(probes[0], original["obs_xy"])]
    probe = choose_probe(world, probes, history[0], policy)
    before = perf_counter()
    observed = observe_world_drop(world, hidden, probe, parent + 3900000, inf["sigma"])
    history.append((probe, observed["obs_xy"]))
    after = perf_counter()
    chosen, details = propose(world, commands, history, policy)
    elapsed = perf_counter() - after + before - start
    record.update(
        probe=asdict(probe),
        probe_calls=(len(probes) - 1) * inf["keep"],
        observations=[xy.tolist() for _, xy in history],
        decision=details,
        planning_ms=1000 * elapsed,
        status="abstained",
    )
    if chosen is None:
        return record
    paths = np.stack(
        [
            [simulate_pymunk(apply_intervention(ref, e), hz)[0] for e in chosen]
            for hz in policy["reference_hz"]
        ]
    )
    travel = peaks(paths).mean(-1)
    record.update(
        verifications=1,
        reference_checks=travel.size,
        offsets=[asdict(e) for e in chosen],
        edited_xy=paths[:, 0].tolist(),
        travel_m=travel.tolist(),
        worst_m=float(travel.min()),
        status="verified" if travel.min() >= policy["goal_m"] else "missed",
    )
    return record


def run(parent, n, output, config=Path("configs/rank-policy.json")):
    from .factor_figures import draw

    if parent < 0:
        raise ValueError("Use a nonnegative parent ID")
    torch.set_num_threads(1)
    policy = json.loads(config.read_text())
    root = output or Path(f"artifacts/ranked-worlds-{parent}-{n}")
    root.mkdir(parents=True, exist_ok=True)
    path, marker = root / "results.json", root / "report-kind.json"
    cached = path.exists()
    if cached:
        if not marker.exists() or json.loads(marker.read_text()).get("kind") != KIND:
            raise FileExistsError(path)
        record = json.loads(path.read_text())
        if (parent, n, policy) != (record["parent"], record["n"], record["policy"]):
            raise ValueError("Use a new output directory for a different case or policy")
    else:
        if marker.exists():
            raise FileExistsError(marker)
        record = trial(parent, n, policy)
        _write(path, record)
        _write(marker, {"kind": KIND})
    draw(root)
    result = {
        "parent": parent,
        "disks": n,
        "status": record["status"],
        "decoder": "ranked",
        "cached": cached,
        "original_mm": np.round(np.asarray(record["original_m"]) * 1000, 1).tolist(),
        "goal_mm": policy["goal_m"] * 1000,
        "verified_commands": record["verifications"],
        "figure": str(root / "ranked-repair.png"),
        "data": str(path),
    }
    if "decision" in record:
        detail = record["decision"]
        result.update(
            probe=record["probe"]["label"],
            planning_ms=round(record["planning_ms"], 1),
            probe_calls=record["probe_calls"],
            **{k: detail[k] for k in ("observed_calls", "forecast_calls", "full_forecast_calls")},
        )
    if record["verifications"]:
        result.update(
            command=record["offsets"][0],
            predicted_worst_mm=round(1000 * detail["predicted_worst_m"], 1),
            predicted_lower_mm=round(1000 * detail["lower_m"], 1),
            measured_worst_mm=round(1000 * record["worst_m"], 1),
            reference_checks=record["reference_checks"],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export only seed-zero settings and the fitted rank decoder."
    )
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--output", type=Path, default=Path("configs/rank-policy.json"))
    args = parser.parse_args()
    settings = export(args.source)
    if args.output.exists() and json.loads(args.output.read_text()) != settings:
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
