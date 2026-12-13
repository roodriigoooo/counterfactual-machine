"""Independent, single-process contact traces for the numerical exceptions.

Only this offline replay installs instrumentation. It checks the sampled paths
against the archived references before interpreting any contact callbacks.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pymunk

from . import world_engine as engine
from .launch_inference import _impact, flight_window, infer_launch
from .launch_integration_study import _inversion_error
from .structural_repairs import make_layout
from .world_scenarios import observe_world_drop, sample_world_params


def trace_reference(world, hz):
    """Compress consecutive post-solve ticks into active contact intervals."""
    spans, active = [], {}

    class ObservedSpace(pymunk.Space):
        def __init__(self):
            super().__init__()
            self.tick = 0
            self.static_ids = {}
            self.geometries = {100: iter(world.segments), 101: iter(world.bumpers)}

        def add(self, *objects):
            for obj in objects:
                if isinstance(obj, pymunk.Shape) and obj.collision_type in self.geometries:
                    self.static_ids[obj] = next(self.geometries[obj.collision_type]).id
            return super().add(*objects)

        def record(self, arbiter, _space, _data):
            a, b = arbiter.shapes
            i = a.collision_type - 1
            j = b.collision_type - 1 if b not in self.static_ids else None
            obstacle = self.static_ids.get(b)
            key = i, j, obstacle
            row = active.get(key)
            impulse = arbiter.total_impulse.length
            if row is None or row["last"] != self.tick - 1:
                row = {"disk": i, "other": j, "surface": obstacle, "first": self.tick, "max_impulse": 0.0}
                active[key] = row
                spans.append(row)
            row["last"] = self.tick
            row["max_impulse"] = max(row["max_impulse"], impulse)

        def on_collision(self, a, b, **callbacks):
            super().on_collision(a, b, **callbacks, post_solve=self.record)

        def step(self, dt):
            if self.tick == 0:
                for i in range(world.n_bodies):
                    for kind in (100, 101):
                        self.on_collision(i + 1, kind)
            self.tick += 1
            super().step(dt)

    # Limit the temporary override to this module's reference factory.
    factory = SimpleNamespace(**{**vars(pymunk), "Space": ObservedSpace})
    with patch.object(engine, "pymunk", factory):
        path, pairs = engine.simulate_pymunk(world, hz)
    return path, pairs, spans


def _summary(path, reference):
    error = np.linalg.norm(path - reference, axis=-1) * 1000
    return {
        "rmse_mm": float(np.sqrt(np.mean(error**2))),
        "max_mm": float(error.max()),
        "max_by_frame_mm": error.max(1).tolist(),
    }


def _pair_ticks(pair_map):
    return {f"{a}-{b}": int(tick) for (a, b), tick in pair_map.items()}


def _repair(world, reference, hz, target):
    path, pairs, spans = trace_reference(world, hz)
    np.testing.assert_allclose(reference, path, atol=1e-12, rtol=0)
    adaptive, predicted_pairs, contacts = engine.simulate_adaptive(world, hz, record_events=True)
    with patch.object(engine, "_body_can_skip_general", lambda *args: (False,)):
        forced, _, _ = engine.simulate_adaptive(world, hz)
    sweep = {}
    for iterations in (10, 20, 40, 80, 160):
        if iterations == 20:
            p, a = path, adaptive
        else:
            p = engine.simulate_pymunk(world, hz, iterations=iterations)[0]
            a = engine.simulate_adaptive(world, hz, iterations=iterations)[0]
        sweep[str(iterations)] = {
            "same_rate_rmse_mm": _summary(a, p)["rmse_mm"],
            "reference_drift_mm": _summary(p, path)["rmse_mm"],
        }
    return {
        "hz": hz,
        "contacts": spans,
        "first_pairs": _pair_ticks(pairs),
        "adaptive_first_pairs": _pair_ticks(predicted_pairs),
        "adaptive_bumper": [{"disk": c.body_a, "tick": c.tick} for c in contacts if c.target_id == target],
        "actual_bumper": [{"disk": r["disk"], "tick": r["first"]} for r in spans if r["surface"] == target],
        "adaptive": _summary(adaptive, path),
        "no_skip": _summary(forced, path),
        "effect_of_skipping_mm": _summary(adaptive, forced)["max_mm"],
        "iterations": sweep,
    }


def _launch(row, cfg):
    pid, n = row["parent"], row["n"]
    w, probes, _ = make_layout(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    history = []
    for j, label in enumerate(row["observed"]):
        edit = next(e for e in probes if e.label == label)
        drop = observe_world_drop(w, truth, edit, pid + 1100000 + j, cfg["sigma"])
        history.append((edit, drop["obs_xy"]))
    posterior = infer_launch(w, history, cfg["prior"], cfg["sigma"])
    f = flight_window(w, edit, drop["obs_xy"], cfg["sigma"])
    true = truth.to_vector(False)[[0, 1, 3, 4]]
    audit = _inversion_error(w, edit, drop, true, cfg["sigma"])
    np.testing.assert_allclose(audit["max_mm"], row["audit"]["max_mm"], atol=1e-8, rtol=0)
    tick = None
    if f.surface is not None and audit["valid"]:
        tick = int(_impact(f, true[:1], true[1:2], 1920)[0][0])
    world = engine.apply_intervention(engine.apply_world_params(w, truth), edit)
    ref, _, contacts = trace_reference(world, 1920)
    np.testing.assert_allclose(ref, drop["clean_xy"], atol=1e-12, rtol=0)
    stop = (len(f.xy) - 1) * 32
    touches = [c for c in contacts if c["first"] <= stop and 0 in (c["disk"], c["other"])]
    first = touches[0] if touches else None
    if not first:
        reason = "no contact"
    elif first["surface"] != audit["surface"]:
        reason = "different first surface"
    elif tick != first["first"]:
        reason = "different first tick"
    elif len(touches) > 1:
        reason = "additional encounter"
    elif first["first"] < first["last"]:
        reason = "persistent contact"
    else:
        reason = "unresolved"
    return {
        "parent": pid,
        "n": n,
        "drop": len(history),
        "edit": edit.label,
        "audit": audit,
        "estimated_tick": tick,
        "window_last_tick": stop,
        "contacts": touches,
        "fallback": posterior.fallback,
        "used_frames": posterior.stops[-1],
        "free_stop": f.free_stop,
        "reason": reason,
    }


def run(examples, integration, output):
    if (output / "results.json").exists():
        raise FileExistsError(output)
    source = {"examples": examples / "results.json", "launch": integration / "results.json"}
    gallery = json.loads(source["examples"].read_text())
    data = json.loads(source["launch"].read_text())
    cfg = data["config"]
    repairs = []
    for row in gallery["rows"]:
        pid, n = row["parent"], row["n"]
        w, _, menu = make_layout(pid, n)
        truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
        original = engine.apply_world_params(w, truth)
        e = next(e for e in menu if e.label == row["edit"]["label"])
        for rate, measurements in row["actual"].items():
            for name, scene in (("original", original), ("edited", engine.apply_intervention(original, e))):
                record = _repair(scene, measurements[name], int(rate), e.target_id)
                repairs.append({"parent": pid, "case": name, **record})
    launch = [_launch(row, cfg) for row in data["rows"] if row["audit"]["max_mm"] > 1.0]
    result = {
        "pymunk": pymunk.version,
        "munk2d": pymunk.chipmunk_version,
        "source_sha256": {
            name: hashlib.sha256(file.read_bytes()).hexdigest() for name, file in source.items()
        },
        "repairs": repairs,
        "launch": launch,
        "windows": len(data["rows"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")
    (output / "report-kind.json").write_text('{"kind":"contact-replay-v1"}\n')
    print(f"Replayed {len(repairs)} releases and {len(launch)} window exceptions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("artifacts/repair-examples"))
    parser.add_argument("--integration", type=Path, default=Path("artifacts/launch-integration/test"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/contact-replay"))
    args = parser.parse_args()
    run(args.examples, args.integration, args.output)
