"""Compare predicted shelf routes, conditional motion and complete receiver trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .relay_encounter import load, sha, write
from .relay_forecast import forecast, layout
from .shelf_decoder import ARMS, LOCAL, columns, decode, train
from .shelf_routes import CONFIG, ROOT, SPLITS, edits, encode, world_motion


def read_parent(root, parent, split):
    record = load(root / "parents" / f"{parent}.json")
    if (record["protocol"], record["split"], record["parent"]) != (
        sha(CONFIG),
        split,
        parent,
    ):
        raise ValueError(f"Unexpected shelf-route record for {parent}")
    return record["rows"]


def prediction(world, rows, model, cfg, arms=LOCAL):
    p, q, motion = decode(rows, model, cfg)
    grid = columns(rows, "edit_m")
    ticks = columns(rows, "tick")
    active = columns(rows, "eligible")
    normal = columns(rows, "normal")
    count = len(rows)
    replacements = {}
    stacked = np.concatenate(
        [
            world_motion(motion[k], normal, world.direction, world.scene.ball.radius)
            for k in arms
        ]
    )
    for t in np.unique(ticks[active]):
        idx = np.flatnonzero(np.tile(active & (ticks == t), len(arms)))
        replacements[int(t)] = idx, stacked[idx]

    # Independent branches share a vectorized sweep, with one physical continuation per arm.
    path, pair, travel, _ = forecast(
        world,
        np.tile(grid, len(arms)),
        world.receiver.mass,
        cfg["forecast_hz"][0],
        first_bumper_hz=cfg["first_bumper_hz"],
        striker_motion=replacements,
    )
    return (
        p,
        q,
        motion,
        path.reshape(len(arms), count, *path.shape[1:]),
        pair.reshape(len(arms), count),
        travel.reshape(len(arms), count),
    )


def predict_edits(world, grid, model, cfg, arm="routed"):
    """Forecast a legal edit grid using release geometry and fitted coefficients alone."""
    if arm not in LOCAL:
        raise ValueError(f"Expected one local decoder from {LOCAL}")
    _, _, enc = encode(world, grid, cfg)
    rows = [
        dict(edit_m=float(u), **{k: v[i] for k, v in enc.items()})
        for i, u in enumerate(grid)
    ]
    p, q, _, paths, ticks, travel = prediction(world, rows, model, cfg, (arm,))
    return {
        "clock_probabilities": p,
        "route_probabilities": q,
        "path": paths[0],
        "transfer_tick": ticks[0],
        "receiver_travel_m": travel[0],
    }


def profile(root, cfg):
    """Warm, sequential, rotating-order cost for one complete 17-edit prediction."""
    model = load(root / "model.json")
    cases = []

    def timed(arm, world, grid):
        start = perf_counter()
        if arm in LOCAL:
            predict_edits(world, grid, model, cfg, arm)
        else:
            hz = cfg["forecast_hz"][ARMS.index(arm)]
            forecast(
                world,
                grid,
                world.receiver.mass,
                hz,
                first_bumper_hz=cfg["first_bumper_hz"],
            )
        return 1000 * (perf_counter() - start)

    for i in range(6):
        world = layout(cfg["test"][0] + i, True)
        grid = edits(world, "test", cfg)
        order = np.roll(ARMS, i).tolist()
        if i == 0:
            for arm in order:
                timed(arm, world, grid)
        cases.append(
            {
                "parent": cfg["test"][0] + i,
                "ms": {arm: timed(arm, world, grid) for arm in order},
            }
        )
    write(
        root / "timing.json",
        {
            "protocol": sha(CONFIG),
            "grid": cfg["grid"],
            "rows": cases,
            "median_ms": {
                a: float(np.median([c["ms"][a] for c in cases])) for a in ARMS
            },
        },
    )


def evaluate(job, root, cfg, model):
    split, parent = job
    rows = read_parent(root, parent, split)
    world = layout(parent, True)
    p, q, motion, local_paths, local_pair, local_travel = prediction(
        world, rows, model, cfg
    )
    out = {
        "parent": parent,
        "split": split,
        "edit_m": columns(rows, "edit_m").tolist(),
        "eligible": columns(rows, "eligible").tolist(),
        "p_clock": p.tolist(),
        "p_context": q.tolist(),
        "rates": {},
    }
    pairs = dict(zip(ARMS, [*columns(rows, "pair_ticks").T, *local_pair], strict=True))
    travel = dict(zip(ARMS, [*columns(rows, "travel").T, *local_travel], strict=True))
    out["predicted_travel_m"] = {k: v.tolist() for k, v in travel.items()}
    out["predicted_transfer"] = {k: (v >= 0).tolist() for k, v in pairs.items()}
    out["first_transfer_s"] = {}
    for arm, ticks in pairs.items():
        hz = cfg["forecast_hz"][1] if arm == "fine" else cfg["forecast_hz"][0]
        out["first_transfer_s"][arm] = [
            float(t / hz) if t >= 0 else None for t in ticks
        ]
    with np.load(root / "paths" / f"{parent}.npz") as paths:
        forecasts = dict(
            zip(ARMS, [paths["coarse"], paths["fine"], *local_paths], strict=True)
        )
        for h in cfg["reference_hz"]:
            hz = str(h)
            ref = [r["reference"][hz] for r in rows]
            labels = columns(ref, "route")
            target = columns(ref, "motion")
            oracle = decode(rows, model, cfg, route_override=labels)[2]["routed"]
            # Fine and coarse use the same physical landmark for this local-only diagnostic.
            estimates = dict(
                coarse=columns(rows, "base"),
                fine=columns(rows, "refined"),
                **motion,
                oracle=oracle,
            )
            d = {
                "route": labels.tolist(),
                "true_travel_m": columns(ref, "travel_m").tolist(),
                "true_transfer": (columns(ref, "pair_tick") >= 0).tolist(),
                "motion": {},
                "path": {},
            }
            for arm, est in estimates.items():
                e = est - target
                d["motion"][arm] = {
                    "velocity_m_s": np.linalg.norm(e[:, :2], axis=1).tolist(),
                    "rim_m_s": abs(e[:, 2]).tolist(),
                }
            for arm in ARMS:
                squared = ((forecasts[arm] - paths[hz]) ** 2).sum(-1)
                d["path"][arm] = (1000 * np.sqrt(squared.mean(axis=1))).tolist()
            out["rates"][hz] = d
    write(root / "evaluated" / f"{parent}.json", out)


def run(root, workers):
    cfg = load(CONFIG)
    torch.set_num_threads(1)
    train_rows = [
        row
        for parent in range(cfg["fit"][0], sum(cfg["fit"]))
        for row in read_parent(root, parent, "fit")
    ]
    model = train(train_rows, cfg)
    write(root / "model.json", dict(protocol=sha(CONFIG), **model))
    jobs = [(s, i) for s in SPLITS[1:] for i in range(cfg[s][0], sum(cfg[s]))]
    jobs.append(("archive", cfg["archive"][0]))
    with ProcessPoolExecutor(workers) as pool:
        for n, _ in enumerate(
            pool.map(partial(evaluate, root=root, cfg=cfg, model=model), jobs), 1
        ):
            if n % 20 == 0 or n == len(jobs):
                print(f"Evaluated {n}/{len(jobs)} shelf parents", flush=True)
    from .shelf_results import summarize

    summarize(root, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.timing:
        profile(args.output, load(CONFIG))
    elif args.summary_only:
        from .shelf_results import summarize

        summarize(args.output, load(CONFIG))
    else:
        run(args.output, args.workers)
