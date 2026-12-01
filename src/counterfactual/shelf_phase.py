"""Retrospective clock and contact-frame alignment for the frozen shelf-route test set."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .relay_encounter import load, sha, write
from .relay_forecast import layout
from .relay_probability import estimate
from .relay_world import release
from .shelf_routes import CONFIG, ROOT, frame, local_motion


def audit(parent, root, cfg):
    world = layout(parent, True)
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    coarse = cfg["forecast_hz"][0]
    rows = load(root / "parents" / f"{parent}.json")["rows"]
    out = []
    for i, row in enumerate(rows):
        pred = row["routes"][0]
        for h in cfg["reference_hz"]:
            ref = row["reference"][str(h)]
            if pred == 2 or ref["route"] != pred:
                continue
            onset = ref["first_tick"]
            offset = cfg["post_ticks_480"]
            ref_tick = onset + offset * (h // coarse)
            if (
                ref_tick > round(world.scene.horizon * h)
                or row["tick"] - row["coarse_anchor"] != offset
            ):
                continue
            capture = {}

            def observe(t, bodies, capture=capture, onset=onset, ref_tick=ref_tick):
                if t == onset or t == ref_tick:
                    b = bodies[0]
                    capture[t] = np.array(
                        [*b.position, *b.velocity, b.angular_velocity]
                    )

            _, events, _ = release(world, row["edit_m"], h, observe=observe)
            if events.get("transfer", -1) != ref["pair_tick"]:
                raise ValueError("Reference replay diverged")
            n0 = np.asarray(row["normal"])
            n1 = frame(capture[onset][:2], shelf, world.direction)[0]
            v0 = np.asarray(row["base"])
            v1 = local_motion(
                capture[ref_tick], n0, world.direction, world.scene.ball.radius
            )
            v2 = local_motion(
                capture[ref_tick], n1, world.direction, world.scene.ball.radius
            )

            def speed_error(target, v0=v0):
                return float(np.linalg.norm(v0[:2] - target[:2]))

            out.append(
                {
                    "index": i,
                    "hz": h,
                    "route": pred,
                    "onset_delta_ms": 1000
                    * (onset / h - row["coarse_anchor"] / coarse),
                    "preimpact_target": onset > row["tick"] * (h // coarse),
                    "angle_deg": float(np.degrees(np.arccos(np.clip(n0 @ n1, -1, 1)))),
                    "clock_m_s": speed_error(ref["motion"]),
                    "phase_m_s": speed_error(v1),
                    "frame_m_s": speed_error(v2),
                }
            )
    return {"parent": parent, "rows": out}


def stats(rows):
    delta = np.array([r["onset_delta_ms"] for r in rows])
    return {
        "edits": len(rows),
        "preimpact": sum(r["preimpact_target"] for r in rows),
        "median_abs_onset_ms": float(np.median(abs(delta))),
        "p95_abs_onset_ms": float(np.quantile(abs(delta), 0.95)),
        "median_angle_deg": float(np.median([r["angle_deg"] for r in rows])),
        "means": {
            key: float(np.mean([r[key] for r in rows]))
            for key in ("clock_m_s", "phase_m_s", "frame_m_s")
        },
    }


def run(root, workers):
    cfg = load(CONFIG)
    parents = [*range(cfg["test"][0], sum(cfg["test"])), cfg["archive"][0]]
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(partial(audit, root=root, cfg=cfg), parents))
    counts = {}
    for h in cfg["reference_hz"]:
        groups = [[r for r in p["rows"] if r["hz"] == h] for p in data[:-1]]
        all_rows = [r for g in groups for r in g]
        counts[str(h)] = {
            "all": stats(all_rows),
            "phase_minus_clock_m_s": estimate(
                [
                    np.mean([r["phase_m_s"] - r["clock_m_s"] for r in g])
                    for g in groups
                    if g
                ],
                cfg["seed"],
                cfg["bootstrap"],
            ),
            "face": stats([r for r in all_rows if r["route"] == 0]),
            "end": stats([r for r in all_rows if r["route"] == 1]),
        }
    write(
        root / "phase.json",
        {
            "protocol": sha(CONFIG),
            "results_sha256": sha(root / "results.json"),
            "rates": counts,
            "parents": data,
        },
    )
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
