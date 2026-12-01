"""Fresh confirmation study comparing adaptive event-driven 1920/3840 Hz against fixed-step solvers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from .relay_adaptive import adaptive_forecast
from .relay_encounter import load, sha, write
from .relay_forecast import forecast, layout
from .relay_probability import estimate
from .relay_world import release

CONFIG = Path("configs/relay-adaptive.json")
ROOT = Path("artifacts/relay-adaptive")


def _run_arm(arm, world, grid, cfg, record_events=False):
    if arm == "fixed_480":
        return forecast(world, grid, world.receiver.mass, 480, first_bumper_hz=cfg["first_bumper_hz"])
    if arm == "fixed_960":
        return forecast(world, grid, world.receiver.mass, 960, first_bumper_hz=cfg["first_bumper_hz"])
    if arm == "fixed_1920":
        return forecast(world, grid, world.receiver.mass, 1920)
    if arm == "adaptive_1920":
        return adaptive_forecast(world, grid, world.receiver.mass, 1920, record_events=record_events)
    if arm == "adaptive_3840":
        return adaptive_forecast(world, grid, world.receiver.mass, 3840, record_events=record_events)
    raise ValueError(f"Unknown arm: {arm}")


def evaluate_parent(parent, cfg):
    world = layout(parent, True)
    grid = np.linspace(-world.scene.ball.radius, world.scene.ball.radius, cfg["grid"])
    arms = cfg["arms"]

    ref_paths = {}
    ref_transfers = {}
    ref_travels = {}
    for hz in cfg["reference_hz"]:
        paths, transfers, travels = [], [], []
        for u in grid:
            xy, events, travel = release(world, float(u), hz)
            paths.append(xy[:: hz // 60])
            transfers.append(events.get("transfer", -1) >= 0)
            travels.append(travel)
        ref_paths[str(hz)] = np.stack(paths)
        ref_transfers[str(hz)] = np.asarray(transfers, dtype=bool)
        ref_travels[str(hz)] = np.asarray(travels, dtype=float)

    arm_outputs = {}
    event_counts = []
    for arm in arms:
        if arm == "adaptive_1920":
            path, pair, travel, residual, events = _run_arm(arm, world, grid, cfg, record_events=True)
            counts = np.zeros(len(grid), dtype=int)
            for ev in events:
                counts[ev.row] += 1
            event_counts = counts.tolist()
        else:
            path, pair, travel, residual = _run_arm(arm, world, grid, cfg, record_events=False)
        arm_outputs[arm] = (path, pair >= 0, travel, float(residual))

    rates = {}
    for hz in cfg["reference_hz"]:
        hz_s = str(hz)
        rp = ref_paths[hz_s]
        rt = ref_transfers[hz_s]
        rtr = ref_travels[hz_s]
        by_arm = {}
        for arm in arms:
            path, pred_tr, travel, residual = arm_outputs[arm]
            sq_s = ((path[:, :, 0] - rp[:, :, 0]) ** 2).sum(-1)
            sq_r = ((path[:, :, 1] - rp[:, :, 1]) ** 2).sum(-1)
            rmse_s = 1000.0 * np.sqrt(sq_s.mean(axis=1))
            rmse_r = 1000.0 * np.sqrt(sq_r.mean(axis=1))
            tr_err = 1000.0 * np.abs(travel - rtr)
            by_arm[arm] = {
                "striker_mm": float(rmse_s.mean()),
                "receiver_mm": float(rmse_r.mean()),
                "receiver_max_edit_mm": float(rmse_r.max()),
                "travel_mae_mm": float(tr_err.mean()),
                "invented": int((pred_tr & ~rt).sum()),
                "missed": int((~pred_tr & rt).sum()),
                "residual_momentum": residual,
            }
        rates[hz_s] = by_arm

    return {
        "parent": parent,
        "event_counts": event_counts,
        "rates": rates,
    }


def evaluate_archive(cfg):
    parent, edit = cfg["archive"]
    world = layout(parent, True)
    grid = np.array([edit])
    ref = {}
    for hz in cfg["reference_hz"]:
        xy, events, travel = release(world, edit, hz)
        ref[str(hz)] = {
            "path": xy[:: hz // 60],
            "transfer_tick": int(events.get("transfer", -1)),
            "travel_m": float(travel),
        }

    path, pair, travel, residual, events = adaptive_forecast(
        world, grid, world.receiver.mass, 1920, record_events=True
    )
    path3840, pair3840, travel3840, _ = adaptive_forecast(
        world, grid, world.receiver.mass, 3840
    )
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    timeline = [
        {
            "time_s": ev.time_s,
            "tick": ev.tick,
            "body_a": ev.body_a,
            "target": ev.target,
            "position": list(ev.position),
            "normal": list(ev.normal),
            "edge_margin_m": ev.edge_margin_m,
            "impulse_n": ev.impulse_n,
        }
        for ev in events
    ]
    metrics = {}
    for hz in cfg["reference_hz"]:
        hz_s = str(hz)
        rp = ref[hz_s]["path"]
        for name, p_arr, tr_arr, pr_arr in [
            ("adaptive_1920", path[0], travel[0], pair[0]),
            ("adaptive_3840", path3840[0], travel3840[0], pair3840[0]),
        ]:
            sq_s = ((p_arr[:, 0] - rp[:, 0]) ** 2).sum(-1)
            sq_r = ((p_arr[:, 1] - rp[:, 1]) ** 2).sum(-1)
            metrics.setdefault(hz_s, {})[name] = {
                "striker_mm": float(1000.0 * np.sqrt(sq_s.mean())),
                "receiver_mm": float(1000.0 * np.sqrt(sq_r.mean())),
                "travel_mm": float(1000.0 * tr_arr),
                "true_travel_mm": float(1000.0 * ref[hz_s]["travel_m"]),
                "transfer": bool(pr_arr >= 0),
                "true_transfer": bool(ref[hz_s]["transfer_tick"] >= 0),
            }
    return {
        "parent": parent,
        "edit_m": edit,
        "bumper": {"position": [world.scene.bumper.position[0] + edit, world.scene.bumper.position[1]], "radius": world.scene.bumper.radius},
        "shelf": {"a": list(shelf.a), "b": list(shelf.b), "radius": shelf.radius},
        "striker_radius_m": world.scene.ball.radius,
        "receiver_radius_m": world.receiver.radius,
        "adaptive_1920_path": path[0].tolist(),
        "reference_1920_path": ref["1920"]["path"].tolist(),
        "events": timeline,
        "metrics": metrics,
    }


def profile(cfg):
    """Warm, sequential, rotating-order runtime across timing_parents for 17-edit grids."""
    arms = cfg["arms"]
    start_parent = cfg["parents"][0]
    n_timing = cfg["timing_parents"]
    rows = []
    # Warm-up pass on first parent
    w0 = layout(start_parent, True)
    g0 = np.linspace(-w0.scene.ball.radius, w0.scene.ball.radius, cfg["grid"])
    for arm in arms:
        _run_arm(arm, w0, g0, cfg, record_events=(arm == "adaptive_1920"))

    for i in range(n_timing):
        parent = start_parent + i
        world = layout(parent, True)
        grid = np.linspace(-world.scene.ball.radius, world.scene.ball.radius, cfg["grid"])
        order = np.roll(arms, i).tolist()
        ms = {}
        for arm in order:
            t0 = perf_counter()
            _run_arm(arm, world, grid, cfg, record_events=False)
            ms[arm] = 1000.0 * (perf_counter() - t0)
        t0 = perf_counter()
        _run_arm("adaptive_1920", world, grid, cfg, record_events=True)
        ms["adaptive_1920_events"] = 1000.0 * (perf_counter() - t0)
        rows.append({"parent": parent, "ms": ms})

    keys = [*arms, "adaptive_1920_events"]
    return {
        "grid": cfg["grid"],
        "parents": n_timing,
        "rows": rows,
        "median_ms": {k: float(np.median([r["ms"][k] for r in rows])) for k in keys},
        "p90_ms": {k: float(np.quantile([r["ms"][k] for r in rows], 0.9)) for k in keys},
    }


def run(root, workers):
    cfg = load(CONFIG)
    start, count = cfg["parents"]
    parents = list(range(start, start + count))
    with ProcessPoolExecutor(workers) as pool:
        records = list(pool.map(partial(evaluate_parent, cfg=cfg), parents))

    timing = profile(cfg)
    archive = evaluate_archive(cfg)

    arms = cfg["arms"]
    summary = {}
    contrasts = {}
    for hz in cfg["reference_hz"]:
        hz_s = str(hz)
        summary[hz_s] = {}
        per_parent = {arm: np.array([r["rates"][hz_s][arm]["receiver_mm"] for r in records]) for arm in arms}
        for arm in arms:
            striker = np.array([r["rates"][hz_s][arm]["striker_mm"] for r in records])
            recv = per_parent[arm]
            t_mae = np.array([r["rates"][hz_s][arm]["travel_mae_mm"] for r in records])
            inv = sum(r["rates"][hz_s][arm]["invented"] for r in records)
            miss = sum(r["rates"][hz_s][arm]["missed"] for r in records)
            worst_i = int(np.argmax(recv))
            summary[hz_s][arm] = {
                "receiver_mm": float(recv.mean()),
                "receiver_p90_mm": float(np.quantile(recv, 0.9)),
                "receiver_worst_mm": float(recv[worst_i]),
                "worst_parent": int(records[worst_i]["parent"]),
                "striker_mm": float(striker.mean()),
                "travel_mae_mm": float(t_mae.mean()),
                "invented": int(inv),
                "missed": int(miss),
                "parent_receiver_mm": recv.tolist(),
            }
        contrasts[hz_s] = {}
        for a, b in [
            ("adaptive_1920", "fixed_960"),
            ("adaptive_1920", "fixed_1920"),
            ("adaptive_1920", "fixed_480"),
            ("adaptive_3840", "fixed_960"),
            ("adaptive_3840", "adaptive_1920"),
        ]:
            contrasts[hz_s][f"{a}_minus_{b}_mm"] = estimate(
                per_parent[a] - per_parent[b], cfg["seed"], cfg["bootstrap"]
            )

    gate_passed = (
        contrasts["1920"]["adaptive_1920_minus_fixed_960_mm"]["ci95"][1] < 0.0
        and contrasts["3840"]["adaptive_1920_minus_fixed_960_mm"]["ci95"][1] < 0.0
        and timing["median_ms"]["adaptive_1920"] < timing["median_ms"]["fixed_960"]
    )
    all_ev = [c for r in records for c in r["event_counts"]]

    out = {
        "protocol": sha(CONFIG),
        "parents": cfg["parents"],
        "grid": cfg["grid"],
        "arms": arms,
        "gate_passed": bool(gate_passed),
        "events_per_edit": {
            "mean": float(np.mean(all_ev)),
            "median": float(np.median(all_ev)),
            "p95": float(np.quantile(all_ev, 0.95)),
            "max": int(np.max(all_ev)),
        },
        "summary": summary,
        "contrasts": contrasts,
        "timing": timing,
        "archive": archive,
    }
    write(root / "results.json", out)
    write(root / "report-kind.json", {"kind": "relay-adaptive-v1"})
    print(f"Gate passed: {gate_passed}")
    for hz_s in ("1920", "3840"):
        print(f"=== {hz_s} Hz reference (48 fresh parents, 816 edits) ===")
        for arm in arms:
            s = summary[hz_s][arm]
            print(
                f"  {arm:14s}: recv={s['receiver_mm']:6.3f}mm (p90={s['receiver_p90_mm']:6.2f}, "
                f"max={s['receiver_worst_mm']:6.2f}) inv/miss={s['invented']}/{s['missed']} "
                f"med_ms={timing['median_ms'][arm]:6.1f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
