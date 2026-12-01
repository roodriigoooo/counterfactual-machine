"""Measure finite shelf encounters with independent analytic shadows and callback labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .relay_encounter import load, sha, write
from .relay_forecast import forecast, layout
from .relay_world import release

CONFIG = Path("configs/shelf-routes.json")
ROOT = Path("artifacts/shelf-routes")
ROUTES = ("face", "end", "bypass")
SPLITS = ("fit", "calibration_a", "calibration_b", "test")
FEATURES = (
    "edge_margin_m",
    "normal_x",
    "normal_y",
    "incoming_normal_m_s",
    "incoming_tangent_m_s",
    "incoming_rim_m_s",
    "min_surface_gap_m",
    "anchor_s",
    "prior_floor",
    "prior_transfer",
    "clock_edge_delta_m",
    "clock_time_delta_s",
    "clock_normal_delta_m_s",
    "clock_tangent_delta_m_s",
    "clock_rim_delta_m_s",
)


def frame(xy, shelf, direction):
    """Normal and signed edge margin of a horizontal capsule in the reflected world."""
    left, right = sorted((shelf.a[0], shelf.b[0]))
    edge = np.maximum(left - xy[..., 0], xy[..., 0] - right)
    dx = direction * (xy[..., 0] - np.clip(xy[..., 0], left, right))
    dy = xy[..., 1] - shelf.a[1]
    distance = np.hypot(dx, dy)
    normal = np.stack((dx, dy), -1) / np.maximum(distance[..., None], 1e-12)
    return normal, edge, distance


def local_motion(state, normal, direction, radius):
    vx, vy = direction * state[..., 2], state[..., 3]
    nx, ny = normal[..., 0], normal[..., 1]
    return np.stack(
        (vx * nx + vy * ny, vy * nx - vx * ny, direction * radius * state[..., 4]), -1
    )


def world_motion(local, normal, direction, radius):
    vn, vt, rim = local.T
    nx, ny = normal.T
    return np.column_stack(
        (direction * (vn * nx - vt * ny), vn * ny + vt * nx, direction * rim / radius)
    )


def shadow(world, grid, hz, cfg):
    size = round(world.scene.horizon * hz) + 1
    state = np.empty((size, len(grid), 5))
    shelf_ticks = np.full(len(grid), -1)
    floor_ticks = shelf_ticks.copy()

    def observe(tick, xy, v, w, contacts):
        state[tick, :, :2] = xy[:, 0]
        state[tick, :, 2:4] = v[:, 0]
        state[tick, :, 4] = w[:, 0]
        for a, name, rows in contacts:
            if a == 0 and name in ("floor", "shelf"):
                ticks = shelf_ticks if name == "shelf" else floor_ticks
                ticks[rows[ticks[rows] < 0]] = tick

    path, pair, travel, _ = forecast(
        world,
        grid,
        world.receiver.mass,
        hz,
        first_bumper_hz=cfg["first_bumper_hz"],
        observe=observe,
    )
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    normals, edges, distances = frame(state[..., :2], shelf, world.direction)
    gap = distances - world.scene.ball.radius - shelf.radius
    anchor = np.where(shelf_ticks >= 0, shelf_ticks, gap.argmin(axis=0))
    cols = np.arange(len(grid))
    at = (anchor, cols)
    return {
        "path": path,
        "pair": pair,
        "travel": travel,
        "state": state,
        "tick": anchor,
        "route": np.where(shelf_ticks < 0, 2, (edges[at] > 0).astype(int)),
        "normal": normals[at],
        "edge": edges[at],
        "gap": gap[at],
        "floor": (floor_ticks >= 0) & (floor_ticks < anchor),
        "transfer": (pair >= 0) & (pair < anchor),
    }


def encode(world, grid, cfg):
    coarse, fine = cfg["forecast_hz"]
    a, b = (shadow(world, grid, h, cfg) for h in (coarse, fine))
    col = np.arange(len(grid))
    tick = np.minimum(a["tick"] + cfg["post_ticks_480"], len(a["state"]) - 1)
    radius, direction = world.scene.ball.radius, world.direction

    def project(sh, t):
        return local_motion(sh["state"][t, col], a["normal"], direction, radius)

    incoming = project(a, np.maximum(0, a["tick"] - 1))
    base, refined = project(a, tick), project(b, tick * (fine // coarse))
    x = np.column_stack(
        (
            a["edge"],
            a["normal"],
            incoming,
            a["gap"],
            a["tick"] / coarse,
            a["floor"],
            a["transfer"],
            b["edge"] - a["edge"],
            b["tick"] / fine - a["tick"] / coarse,
            refined - base,
        )
    )
    return (
        a,
        b,
        {
            "x": x,
            "normal": a["normal"],
            "tick": tick,
            "base": base,
            "refined": refined,
            "eligible": a["gap"] <= cfg["capture_m"],
            "routes": np.column_stack((a["route"], b["route"])),
        },
    )


def reference(world, edit, hz, tick, coarse, normal):
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    begins, shelf_hits = [], []
    cursor, sample = 0, None

    def observe(t, bodies):
        nonlocal cursor, sample
        if t == tick * (hz // coarse):
            b = bodies[0]
            sample = local_motion(
                np.array([*b.position, *b.velocity, b.angular_velocity]),
                normal,
                world.direction,
                world.scene.ball.radius,
            )
        while cursor < len(begins):
            _, body, name = begins[cursor]
            cursor += 1
            if body == 0 and name == "shelf":
                x = bodies[0].position.x
                left, right = sorted((shelf.a[0], shelf.b[0]))
                shelf_hits.append((t, max(left - x, x - right)))

    xy, events, travel = release(world, edit, hz, observe=observe, static_begins=begins)
    onset, edge = shelf_hits[0] if shelf_hits else (-1, None)
    route = 2 if edge is None else int(edge > 0)
    info = {
        "route": route,
        "first_tick": onset,
        "first_edge_m": edge,
        "begins": len(shelf_hits),
        "pair_tick": events.get("transfer", -1),
        "travel_m": travel,
        "motion": sample.tolist(),
    }
    return info, xy[:: hz // 60]


def edits(world, split, cfg):
    if split == "archive":
        return np.array([cfg["archive"][1]])
    return np.linspace(-world.scene.ball.radius, world.scene.ball.radius, cfg["grid"])


def measure(job, root, cfg):
    split, parent = job
    output = root / "parents" / f"{parent}.json"
    traces = root / "paths" / f"{parent}.npz"
    if output.exists() and traces.exists():
        if load(output)["protocol"] != sha(CONFIG):
            raise ValueError(f"Protocol changed for {parent}")
        return
    world = layout(parent, True)
    grid = edits(world, split, cfg)
    a, b, enc = encode(world, grid, cfg)
    rows = []
    paths = {"coarse": a["path"], "fine": b["path"]}
    for i, u in enumerate(grid):
        row = {k: v[i].tolist() for k, v in enc.items()}
        row.update(
            edit_m=float(u),
            coarse_anchor=int(a["tick"][i]),
            travel=[float(s["travel"][i]) for s in (a, b)],
            pair_ticks=[int(s["pair"][i]) for s in (a, b)],
            reference={},
        )
        rows.append(row)
    for hz in cfg["reference_hz"]:
        ref = []
        for row in rows:
            result, xy = reference(
                world,
                row["edit_m"],
                hz,
                row["tick"],
                cfg["forecast_hz"][0],
                np.array(row["normal"]),
            )
            row["reference"][str(hz)] = result
            ref.append(xy)
        paths[str(hz)] = np.stack(ref)
    traces.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(traces, **paths)
    write(
        output,
        {"protocol": sha(CONFIG), "split": split, "parent": parent, "rows": rows},
    )


def run(root, workers):
    cfg = load(CONFIG)
    jobs = [
        (split, parent)
        for split in SPLITS
        for parent in range(cfg[split][0], sum(cfg[split]))
    ] + [("archive", cfg["archive"][0])]
    if len({p for _, p in jobs}) != len(jobs):
        raise ValueError("Parent splits overlap")
    with ProcessPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(partial(measure, root=root, cfg=cfg), jobs), 1):
            if n % 10 == 0 or n == len(jobs):
                print(f"Recorded {n}/{len(jobs)} shelf parents", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
