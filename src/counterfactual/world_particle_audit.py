"""Paired budget and proposal-support audit with one, two, or three observed releases."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
)
from .structural_repairs import make_layout
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import (
    infer_world_gnn_amortized,
    infer_world_gnn_smc,
    rollout_world_posterior,
    select_multidof_eig_probe,
)


def _init(cfg, source):
    global MODEL
    torch.set_num_threads(1)
    MODEL = EntityEventGraphAbducer.from_config(cfg)
    MODEL.load_state_dict(
        torch.load(source / "seed-0" / "entity_abducer.pt", weights_only=True)
    )
    MODEL.eval()


def _parent(task):
    pid, n, cfg, tau = task
    world, probes, targets = make_layout(pid, n)
    true_params = sample_world_params(
        np.random.default_rng(pid + 777000), n, cfg["prior"]
    )
    ref = apply_world_params(world, true_params)
    # Always score the same unseen launch edit and bumper edit across budgets and drop counts.
    targets = [next(e for e in targets if e.kind == kind) for kind in ("bumper_xy", "launch_vel")]
    truth = np.stack([simulate_pymunk(apply_intervention(ref, e))[0] for e in targets])
    used = set()
    idx = 0
    drops, observations, rows = [], [], []
    for m in (1, 2, 3):
        edit = probes[idx]
        used.add(idx)
        ob = observe_world_drop(
            world, true_params, edit, pid + 900000 + m, cfg["sigma_obs_m"]
        )
        observations.append((edit, ob["obs_xy"]))
        drops.append(encode_world_drop(world, edit, ob["obs_xy"], cfg["prior"]))
        blocks = predict_world_posterior(MODEL, drops)
        if m < 3:
            th, w, _ = infer_world_gnn_amortized(
                world, blocks, cfg, pid + 17 * m, cfg["prior"]
            )
            ro = rollout_world_posterior(world, probes, th, w, len(w))
            idx, _, _ = select_multidof_eig_probe(ro, probes, used)
        for name, budget, prior_share in (
            ("original", 24, cfg["defensive_prior_weight_r1"]),
            ("half_prior", 24, 0.5),
            ("half_prior", 96, 0.5),
        ):
            options = dict(
                cfg,
                smc_round1_particles=budget // 2,
                smc_round2_particles=budget // 2,
                defensive_prior_weight_r1=prior_share,
            )
            th, w, ess, _ = infer_world_gnn_smc(
                world, observations, blocks, options, tau, pid + 30 * m, cfg["prior"]
            )
            # Retain every particle when scoring both edits, so compression cannot explain the result.
            ro = rollout_world_posterior(world, targets, th, w, len(w))
            rmse = np.sqrt(np.square(ro["mean_path"] - truth).sum(-1).mean()) * 1000
            rows.append(
                dict(
                    parent=pid,
                    n=n,
                    drops=m,
                    observed=[e.label for e, _ in observations],
                    scored=[e.label for e in targets],
                    proposal=name,
                    budget=budget,
                    particle_drops=m * budget,
                    ess=ess,
                    rmse_mm=float(rmse),
                )
            )
    return rows


def run(source, output, workers):
    report = json.loads((source / "results.json").read_text())
    cfg, tau = report["config"], report["calibrated_taus"]["gnn_smc"]
    # Independent development cohort; every budget sees the same graph-conditioned observations.
    tasks = [(380000 + 100 * n + i, n, cfg, tau) for n in (2, 4, 6) for i in range(8)]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(cfg, source)
    ) as pool:
        rows = [row for batch in pool.map(_parent, tasks) for row in batch]
    summary = []
    for m in (1, 2, 3):
        for name, budget in (("original", 24), ("half_prior", 24), ("half_prior", 96)):
            group = [
                r
                for r in rows
                if (r["drops"], r["proposal"], r["budget"]) == (m, name, budget)
            ]
            ess = np.array([r["ess"] for r in group])
            errors = np.array([r["rmse_mm"] for r in group])
            summary.append(
                dict(
                    drops=m,
                    proposal=name,
                    budget=budget,
                    parents=len(ess),
                    median_ess=float(np.median(ess)),
                    ess_at_least_four=int((ess >= 4).sum()),
                    mean_rmse_mm=float(errors.mean()),
                )
            )
    (output / "results.json").write_text(
        json.dumps(
            {
                "tau": tau,
                "source": str(source),
                "model_seed": 0,
                "model_sha256": hashlib.sha256((source / "seed-0/entity_abducer.pt").read_bytes()).hexdigest(),
                "summary": summary,
                "parents": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (output / "report-kind.json").write_text('{"kind":"world-particle-audit-v1"}\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("artifacts/structural-generalization-v2")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/world-particle-audit")
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.source, args.output, args.workers)
