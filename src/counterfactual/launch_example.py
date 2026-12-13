"""Find an illustrative change of friction identifiability in the launch audit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .launch_inference import _cdf, flight_window, infer_launch
from .structural_repairs import make_layout
from .world_engine import StaticDisk
from .world_scenarios import observe_world_drop, sample_world_params


def friction_cdf(posterior, grid):
    """Marginalize the piecewise uniform / truncated-normal friction mixture."""
    _, _, _, flat, lo, hi, center, scale, p0, dp = posterior.points.T
    values = []
    for x in grid:
        # Negative scales use reflection to avoid subtracting upper tail probabilities.
        lower = (_cdf((np.clip(x, lo, hi) - center) / scale) - p0) / np.where(flat, 1, dp)
        cdf = np.where(flat, (x - lo) / (hi - lo), np.where(scale > 0, lower, 1 - lower))
        values.append(
            float(posterior.weights @ np.where(x <= lo, 0, np.where(x >= hi, 1, np.clip(cdf, 0, 1))))
        )
    return values


def _illustration(audit):
    """Take the first case with a large contraction, without checking the true parameter."""
    rows = audit["rows"]

    def width(row):
        lo, hi = row["default"]["interval"]
        return hi[3] - lo[3]

    for one, two in zip(rows[::2], rows[1::2], strict=True):
        if width(one) > 0.25 and width(two) < 0.075 and two["default"]["surfaces"] == ["bumper_0"] * 2:
            return one, two
    raise ValueError("No qualifying pair in this launch audit")


def extract(source):
    audit = json.loads(source.read_text())
    one, two = _illustration(audit)
    pid, n = two["parent"], two["n"]
    sigma, prior = audit["sigma_obs_m"], audit["prior"]
    world, probes, _ = make_layout(pid, n)
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, prior)
    grid = np.linspace(*prior["friction"], 301)
    observations, cdfs, samples, flat_mass = [], [], [], []
    for j, row in enumerate((one, two)):
        edit = next(e for e in probes if e.label == row["observed"][-1])
        track = observe_world_drop(world, truth, edit, pid + j + 1100000, sigma)["obs_xy"]
        observations.append((edit, track))
        posterior = infer_launch(world, observations, prior, sigma)
        sample = posterior.sample(np.random.default_rng(pid), 4096)
        np.testing.assert_allclose(sample.mean(0), row["default"]["mean"], rtol=1e-8)
        cdfs.append(friction_cdf(posterior, grid))
        samples.append(sample[:1200, 2:].tolist())
        flat_mass.append(float(posterior.weights @ posterior.points[:, 3]))

    tracks = []
    for edit, xy in observations:
        drop = flight_window(world, edit, xy, sigma)
        if not isinstance(drop.surface, StaticDisk):
            raise TypeError("This example requires a round bumper")
        tracks.append(
            {
                "edit": edit.label,
                "dy_mm": edit.dy * 1000,
                "xy": drop.xy.tolist(),
                "position": drop.surface.position,
                "radius": drop.surface.radius,
                "impact_frame": drop.impact_frame,
            }
        )
    return {
        "parent": pid,
        "grid": grid.tolist(),
        "friction_cdf": cdfs,
        "truth": two["truth"][3],
        "tracks": tracks,
        "restitution": two["truth"][2],
        "samples": samples,
        "flat_mass": flat_mass,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rule": "First bumper_0 pair with 90% friction interval widths > 0.25 then < 0.075",
        "eligible_parents": len(audit["rows"]) // 2,
    }


def run(source, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    result = extract(source)
    with (output / "results.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    (output / "report-kind.json").write_text('{"kind":"launch-example-v1"}\n')
    print(f"Parent {result['parent']}, {len(result['tracks'])} releases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/launch-check/results.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/launch-example"))
    args = parser.parse_args()
    run(args.source, args.output)
