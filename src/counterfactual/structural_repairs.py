"""Calibrate simultaneous trajectory tubes and verify repairs on fresh, two-bumper layouts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .edit_manifold import calibrate_conformal
from .entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
)
from .world_engine import (
    Intervention,
    StaticDisk,
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)
from .world_scenarios import (
    _geometry_valid,
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from .world_smc import (
    infer_world_gnn_amortized,
    infer_world_gnn_smc,
    rollout_world_posterior,
    select_multidof_eig_probe,
    trajectory_tube,
)


def stencil(edit, tolerance):
    """Center and all corners of a finite actuator tolerance box in physical units."""
    axes = {
        "bumper_xy": ("dx", "dy"),
        "segment_pose": ("dx", "dy", "dtheta"),
        "launch_vel": ("dvx", "dvy"),
    }[edit.kind]
    units = {
        "dx": "position_m",
        "dy": "position_m",
        "dtheta": "angle_rad",
        "dvx": "velocity_m_s",
        "dvy": "velocity_m_s",
    }
    return [
        edit,
        *(
            replace(
                edit,
                **{
                    k: getattr(edit, k) + sign * tolerance[units[k]]
                    for k, sign in zip(axes, signs, strict=True)
                },
            )
            for signs in product((-1, 1), repeat=len(axes))
        ),
    ]


def edit_cost(edit, units):
    return float(
        np.linalg.norm(
            [
                edit.dx / units["position_m"],
                edit.dy / units["position_m"],
                edit.dtheta / units["angle_rad"],
                edit.dvx / units["velocity_m_s"],
                edit.dvy / units["velocity_m_s"],
            ]
        )
    )


def travel(paths):
    """Mean across receivers of each receiver's greatest excursion from release."""
    return (
        np.linalg.norm(paths[..., 1:, :] - paths[..., :1, 1:, :], axis=-1)
        .max(axis=-2)
        .mean(axis=-1)
    )


def make_layout(seed, n):
    world, menu = generate_cascade_world(seed, n)
    # An additional fixed-size editable obstacle below the shelf changes the contact graph.
    rng = np.random.default_rng(seed + 1700000)
    for _ in range(100):
        center = (world.direction * rng.uniform(0.1, 0.75), rng.uniform(0.10, 0.4))
        bumper = StaticDisk("bumper_1", center, 0.045, world.bumpers[0].material)
        if any(
            np.linalg.norm(np.subtract(center, b.position))
            < b.radius + bumper.radius + 0.06
            for b in world.bumpers
        ):
            continue
        variant = replace(world, bumpers=(*world.bumpers, bumper))
        if _geometry_valid(variant):
            break
    else:
        raise ValueError(f"No legal auxiliary bumper on parent {seed}")
    extra = [
        Intervention(
            "bumper_xy",
            bumper.id,
            dx=sign * 0.025 * world.direction,
            dy=sign * 0.02,
            label=f"second_bumper_{sign:+d}",
        )
        for sign in (-1, 1)
    ]
    probes = [menu[i] for i in (1, 3, 7, 11, 13)] + extra[:1]
    candidates = [menu[i] for i in (2, 4, 6, 8, 10, 12, 14)] + extra[1:]
    return (
        variant,
        [
            menu[0],
            *(e for e in probes if _geometry_valid(apply_intervention(variant, e))),
        ],
        candidates,
    )


def _init_model(source, seed, cfg):
    global MODEL
    torch.set_num_threads(1)
    MODEL = EntityEventGraphAbducer.from_config(cfg)
    MODEL.load_state_dict(
        torch.load(source / f"seed-{seed}" / "entity_abducer.pt", weights_only=True)
    )
    MODEL.eval()


def _record(args):
    seed, n, cfg, policy = args
    world, probes, candidates = make_layout(seed, n)
    truth = sample_world_params(np.random.default_rng(seed + 777000), n, cfg["prior"])

    def observe(edit, noise_seed):
        ob = observe_world_drop(world, truth, edit, noise_seed, cfg["sigma_obs_m"])
        return ob, encode_world_drop(world, edit, ob["obs_xy"], cfg["prior"])

    def predict(drops, observations, edits, sample_seed):
        blocks = predict_world_posterior(MODEL, drops)
        if policy.get("posterior", "amortized") == "gnn_smc":
            th, w, _, _ = infer_world_gnn_smc(world, observations, blocks, cfg,
                                              policy["tau"], sample_seed, cfg["prior"])
        else:
            th, w, _ = infer_world_gnn_amortized(world, blocks, cfg, sample_seed, cfg["prior"])
        return rollout_world_posterior(world, edits, th, w, cfg["rollout_particles"])

    original, d0 = observe(probes[0], seed + 1100000)
    observations = [(probes[0], original["obs_xy"])]
    _, probe, _ = select_multidof_eig_probe(predict([d0], observations, probes, seed + 73), probes)
    observed, d1 = observe(probe, seed + 3900000)
    edits, groups = [], []
    for candidate in candidates:
        near = stencil(candidate, policy["tolerance"])
        if all(_geometry_valid(apply_intervention(world, edit)) for edit in near):
            groups.append((len(edits), len(near), candidate))
            edits.extend(near)

    # Each selectable action is scored before consulting the reference. All candidate sweeps
    # below are offline labels for evaluating alternate policies and finite-grid solvability.
    observations.append((probe, observed["obs_xy"]))
    ro = predict([d0, d1], observations, edits, seed + 74)
    center, spread = trajectory_tube(ro, quantile=1.0)
    reference = apply_world_params(world, truth)
    by_rate = [
        np.stack(
            [
                simulate_pymunk(apply_intervention(reference, edit), hz)[0]
                for edit in edits
            ]
        )
        for hz in (1920, 3840)
    ]
    true_travel = np.stack([travel(p) for p in by_rate])
    radius_score = max(
        float((np.linalg.norm(p - center, axis=-1) / spread).max())
        for p in by_rate
    )
    sd = np.maximum(ro["sd_target_disp"], 0.008)
    lower_score = float(np.max((ro["mean_target_disp"] - true_travel) / sd))
    path_ad, pairs_ad, _ = simulate_adaptive(reference, hz=1920)
    clean = original["clean_xy"]
    base_3840 = simulate_pymunk(reference, 3840)[0]
    return {
        "seed": seed,
        "n": n,
        "probe": probe.label,
        "new_receivers": sorted(
            set(observed["touched_bodies"]) - set(original["touched_bodies"]) - {0}
        ),
        "initial_travel_m": [float(travel(clean)), float(travel(base_3840))],
        "path_score": radius_score,
        "median_spread_m": float(np.median(spread)),
        "lower_score": lower_score,
        "base_parity_mm": float(
            1000 * np.sqrt(np.square(path_ad - clean).sum(-1).mean())
        ),
        "pair_set_mismatch": set(pairs_ad) != set(original["first_pairs"]),
        "candidates": [
            {
                "label": edit.label,
                "cost": edit_cost(edit, policy["cost_units"]),
                "mean_m": ro["mean_target_disp"][i : i + k].tolist(),
                "sd_m": sd[i : i + k].tolist(),
                "truth_m": true_travel[:, i : i + k].tolist(),
            }
            for i, k, edit in groups
        ],
    }


def select(row, goal, rule, q=0.0):
    eligible = []
    for candidate in row["candidates"]:
        mean = np.array(candidate["mean_m"])
        if rule == "nominal":
            margin = mean[0]
        elif rule == "stencil":
            margin = mean.min()
        elif rule == "calibrated":
            margin = (mean - q * np.array(candidate["sd_m"])).min()
        else:
            raise ValueError(rule)
        if margin >= goal:
            eligible.append(candidate)
    return min(eligible, key=lambda c: (c["cost"], c["label"]), default=None)


def decisions(rows, q, goal):
    failing = [r for r in rows if max(r["initial_travel_m"]) < goal]
    out = {
        "initial_failures": len(failing),
        "parents": len(rows),
        "rate_sensitive_initial": sum(
            min(r["initial_travel_m"]) < goal <= max(r["initial_travel_m"])
            for r in rows
        ),
        "robust_solvable": sum(
            any(np.min(c["truth_m"]) >= goal for c in r["candidates"]) for r in failing
        ),
    }
    for rule in ("nominal", "stencil", "calibrated"):
        selected = [select(r, goal, rule, q) for r in failing]
        chosen = [c for c in selected if c is not None]
        center = sum(int(np.min(np.array(c["truth_m"])[:, 0]) >= goal) for c in chosen)
        robust = sum(int(np.min(c["truth_m"]) >= goal) for c in chosen)
        out[rule] = dict(
            proposed=len(chosen),
            center=center,
            robust=robust,
            failed_center=len(chosen) - center,
            abstained=len(failing) - len(chosen),
        )
    return out


def run(config, output, workers):
    policy = json.loads(config.read_text())
    source = Path(policy["model_dir"])
    cfg = json.loads((source / "training.json").read_text())["config"]
    if policy.get("posterior", "amortized") not in {"gnn_smc", "amortized"}:
        raise ValueError("Unknown repair posterior")
    if policy.get("posterior") == "gnn_smc":
        policy["tau"] = json.loads((source / "results.json").read_text())["calibrated_taus"]["gnn_smc"]
    checkpoint = source / f"seed-{policy['model_seed']}" / "entity_abducer.pt"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    result = {
        "config": policy,
        "model_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "by_n": {},
    }
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_model,
        initargs=(source, policy["model_seed"], cfg),
    ) as pool:
        for i, n in enumerate(policy["body_counts"]):
            splits = []
            for split in ("calibration_start", "evaluation_start"):
                start = policy[split] + i * policy["parents_per_size"]
                splits.append(
                    list(
                        pool.map(
                            _record,
                            [
                                (pid, n, cfg, policy)
                                for pid in range(
                                    start, start + policy["parents_per_size"]
                                )
                            ],
                        )
                    )
                )
            cal, test = splits
            q_path, rank = calibrate_conformal(
                [r["path_score"] for r in cal], policy["alpha"]
            )
            q_goal, _ = calibrate_conformal(
                [r["lower_score"] for r in cal], policy["alpha"]
            )
            result["by_n"][n] = dict(
                calibration=cal,
                evaluation=test,
                q_path=q_path,
                q_goal=q_goal,
                rank=rank,
                covered=sum(r["path_score"] <= q_path for r in test),
                median_radius_m=float(
                    q_path * np.median([r["median_spread_m"] for r in test])
                ),
                decisions=decisions(test, q_goal, policy["goal_m"]),
            )
            print(f"N={n}", result["by_n"][n]["decisions"], flush=True)
    (output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (output / "report-kind.json").write_text(
        json.dumps({"kind": policy["protocol"]}) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/structural-repairs.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/structural-repairs")
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)
