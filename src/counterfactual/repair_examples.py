"""Contrast the first accepted success and miss on the same auxiliary bumper edit."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .structural_repairs import make_layout, stencil, travel
from .world_engine import (
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import rollout_world_posterior


def _progress(xy):
    distance = np.linalg.norm(xy[..., 1:, :] - xy[..., :1, 1:, :], axis=-1)
    return np.maximum.accumulate(distance, axis=-2).mean(-1)


def _capture(source, row, policy):
    pid, n = row["parent"], row["n"]
    stats = row["runs"]["0"]["launch_is"]
    k = stats["choices"]["selected"]
    label = row["labels"][k]
    measured = json.loads((source / "evaluation" / f"{pid}.json").read_text())
    cfg = policy["inference"]
    world, probes, candidates = make_layout(pid, n)
    move = next(e for e in candidates if e.label == label["label"])
    edits = stencil(move, policy["tolerance"])
    probe = next(e for e in probes if e.label == row["probe"])
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    obs = [
        (e, observe_world_drop(world, truth, e, pid + offset, cfg["sigma"])["obs_xy"])
        for e, offset in ((probes[0], 1100000), (probe, 3900000))
    ]
    ev = encode_evidence(world, obs, cfg)
    theta, w, _ = infer_factors(world, obs, ev, None, cfg, pid + 8000000, correct=True)
    ro = rollout_world_posterior(world, [probes[0], *edits], theta, w, cfg["keep"])
    a, b = label["span"]
    frozen = measured["predictions"]["0"]["launch_is"]
    np.testing.assert_allclose(ro["mean_target_disp"][1:], frozen["point_mean"][a:b], atol=1e-11)
    predictions = ro["weights"] @ travel(ro["paths"])
    np.testing.assert_allclose(predictions[1:], frozen["point_mean"][a:b], atol=1e-11)
    ref = apply_world_params(world, truth)
    actual = {}
    for h, hz in enumerate(policy["reference_hz"]):
        original, base_pairs = simulate_pymunk(ref, hz)
        paths, pairs = zip(*(simulate_pymunk(apply_intervention(ref, e), hz) for e in edits))
        np.testing.assert_allclose(travel(np.stack(paths)), measured["truth_m"][h][a:b], atol=1e-11)
        events = []
        for e, path in ((probes[0], original), (move, paths[0])):
            adaptive, _, contacts = simulate_adaptive(apply_intervention(ref, e), hz, record_events=True)
            events.append(
                {
                    "max_discrepancy_mm": float(np.linalg.norm(adaptive - path, axis=-1).max() * 1000),
                    "bumper_hits": [
                        {"disk": event.body_a, "tick": event.tick, "time_s": event.time_s}
                        for event in contacts
                        if event.target_id == move.target_id
                    ],
                }
            )
        actual[hz] = {
            "original": original.tolist(),
            "edited": paths[0].tolist(),
            "original_progress": _progress(original).tolist(),
            "edited_progress": _progress(paths[0]).tolist(),
            "travel_m": travel(np.stack(paths)).tolist(),
            "changed": bool(np.max(abs(original - paths[0])) > 1e-10),
            "first_pairs": [{f"{i}-{j}": t for (i, j), t in x.items()} for x in (base_pairs, pairs[0])],
            "adaptive": events,
        }
    return {
        "parent": pid,
        "n": n,
        "world": asdict(world),
        "edit": asdict(move),
        "shifted": asdict(apply_intervention(world, move).bumpers[1]),
        "robust": label["robust"],
        "probe": probe.label,
        "worst_m": label["worst_m"],
        "joint_lower_m": stats["joint_lower_m"],
        "forecast_m": predictions[1:].tolist(),
        "forecast_progress": np.einsum("k,kmt->mt", ro["weights"], _progress(ro["paths"][:, :2])).tolist(),
        "offsets_mm": [[round(1000 * (e.dx - move.dx)), round(1000 * (e.dy - move.dy))] for e in edits],
        "actual": actual,
    }


def run(source, output):
    torch.set_num_threads(1)
    data = json.loads((source / "results.json").read_text())
    cases = {}
    for row in data["rows"]:
        k = row["runs"]["0"]["launch_is"]["choices"]["selected"]
        if k is None:
            continue
        label = row["labels"][k]
        if label["label"] != "second_bumper_+1" or label["robust"] in cases:
            continue
        cases[label["robust"]] = _capture(source, row, data["protocol"])
    if len(cases) != 2:
        raise ValueError("This gallery requires both a success and a miss")
    record = {
        "source_sha256": hashlib.sha256((source / "results.json").read_bytes()).hexdigest(),
        "goal_m": data["protocol"]["goal_m"],
        "arm": "launch_is",
        "seed": 0,
        "selection": "First success and failure on the selected secondary bumper command",
        "rows": [cases[True], cases[False]],
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
        f.write("\n")
    (output / "report-kind.json").write_text('{"kind":"repair-examples-v1"}\n')
    print([(r["parent"], r["worst_m"]) for r in record["rows"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/factor-repairs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/repair-examples"))
    args = parser.parse_args()
    run(args.source, args.output)
