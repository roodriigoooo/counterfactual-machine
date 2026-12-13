"""The first paired observation with an early hit on one release and a bypass on the other."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pymunk
import torch

from . import world_engine as engine
from .launch_inference import _offset
from .launch_opportunity import identify, resolve
from .route_update import continue_launch
from .structural_repairs import make_layout
from .world_scenarios import observe_world_drop, sample_world_params


def _positions(scene):
    """Capture the exact same reference path at solver ticks instead of frames."""
    track = [scene.bodies[0].position]

    class Recorded(pymunk.Space):
        def add(self, *objects):
            for obj in objects:
                if isinstance(obj, pymunk.Circle) and obj.collision_type == 1:
                    self.striker = obj.body
            super().add(*objects)

        def step(self, dt):
            super().step(dt)
            track.append(tuple(self.striker.position))

    with patch.object(engine, "pymunk", SimpleNamespace(**{**vars(pymunk), "Space": Recorded})):
        path, _ = engine.simulate_pymunk(scene)
    np.testing.assert_allclose(track[::32], path[:, 0], atol=1e-12, rtol=0)
    return np.asarray(track)


def _law(distribution):
    order = np.argsort(distribution.points[:, 2])
    cdf = np.cumsum(distribution.weights[order])
    x = distribution.points[order, 2]
    return {
        "restitution": x.tolist(),
        "cdf": cdf.tolist(),
        "interval": x[np.searchsorted(cdf, [0.05, 0.5, 0.95])].tolist(),
    }


def extract(data):
    switches = [
        r for r in data["rows"] if all(r["flags"]) and r["contacts"][0]["hit"] != r["contacts"][1]["hit"]
    ]
    if not switches:
        raise ValueError("Need a measured switch among two flagged releases")
    r = switches[0]
    cfg = data["protocol"]
    pid, n = r["parent"], r["n"]
    world, probes, _ = make_layout(pid, n)
    hidden = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    windows, releases = [], []
    for j, action in enumerate((probes[0], probes[1 + pid % (len(probes) - 1)])):
        drop = observe_world_drop(world, hidden, action, pid + 1100000 + j, cfg["sigma"])
        flag = identify(world, action, drop["obs_xy"], cfg["sigma"])
        windows.append(flag)
        true_scene = engine.apply_intervention(engine.apply_world_params(world, hidden), action)
        path = _positions(true_scene)
        np.testing.assert_allclose(path[::32], drop["clean_xy"][:, 0], atol=1e-12, rtol=0)
        surface = flag.candidate.surface
        radius = flag.candidate.radius + surface.radius
        stop = (len(flag.candidate.xy) - 1) * 32
        gap = np.linalg.norm(_offset(path[: stop + 1], surface), axis=-1) - radius
        observed = np.linalg.norm(_offset(flag.candidate.xy, surface), axis=-1) - radius
        nearest = int(gap.argmin())
        if bool(gap[nearest] <= 0) != r["contacts"][j]["hit"]:
            raise ArithmeticError("Callback and measured contact disagree")
        args = {"seed": cfg["seeds"][0], "count": cfg["samples"]}
        update = continue_launch(windows, cfg["prior"], cfg["sigma"], **args)
        np.testing.assert_allclose(update.probabilities, r["runs"][j][0]["probabilities"], atol=1e-12, rtol=0)
        turn = resolve(windows, cfg["prior"], cfg["sigma"], mode="nullable", **args)[0]
        p = update.probabilities @ update.routes[:, update.indices.index(j)]
        releases.append(
            {
                "action": asdict(action),
                "surface": surface.id,
                "later": flag.baseline.surface.id,
                "xy": path[: (len(flag.baseline.xy) - 1) * 32 + 1].tolist(),
                "closest_tick": nearest,
                "gap_m": gap.tolist(),
                "measured_gap_m": observed.tolist(),
                "hit_probability": float(p),
                "early": _law(update.short),
                "continued": _law(update.continued),
                "turn": _law(turn),
            }
        )
    return {
        "parent": pid,
        "n": n,
        "switches": len(switches),
        "world": asdict(world),
        "releases": releases,
        "hz": 1920,
        "noise_sd_m": cfg["sigma"],
        "restitution": float(hidden.restitutions[0]),
        "seed": cfg["seeds"][0],
    }


def run(source, output):
    torch.set_num_threads(1)
    raw = (source / "results.json").read_bytes()
    record = extract(json.loads(raw))
    record["source_sha256"] = hashlib.sha256(raw).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.json").open("x") as stream:
        json.dump(record, stream, allow_nan=False)
        stream.write("\n")
    (output / "report-kind.json").write_text('{"kind":"route-example-v1"}\n')
    print(record["parent"], record["switches"])
    for row in record["releases"]:
        print(row["surface"], min(row["gap_m"]) * 1000, row["hit_probability"])
        print({key: row[key]["interval"] for key in ("early", "turn", "continued")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/contact-continuation-law"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/route-example"))
    args = parser.parse_args()
    run(args.source, args.output)
