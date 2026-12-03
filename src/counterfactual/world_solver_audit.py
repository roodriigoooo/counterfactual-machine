"""Independent seeded two-rate path and first-contact audit for the 2–6 disk solver."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pymunk

from .world_engine import apply_intervention, apply_world_params, simulate_adaptive, simulate_pymunk
from .world_scenarios import DEFAULT_PRIOR, generate_cascade_world, sample_world_params


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output / "results.json")
    rows = []
    for n in range(2, 7):
        for seed in range(450000 + n * 100, 450012 + n * 100):
            world, menu = generate_cascade_world(seed, n)
            params = sample_world_params(np.random.default_rng(seed + 777000), n, dict(DEFAULT_PRIOR, striker_mass=None))
            world = apply_world_params(world, params)
            for idx in (0, 2, 7, 13):
                edited = apply_intervention(world, menu[idx])
                for hz in (1920, 3840):
                    start = perf_counter()
                    ref, truth = simulate_pymunk(edited, hz)
                    middle = perf_counter()
                    path, pairs, _ = simulate_adaptive(edited, hz)
                    end = perf_counter()
                    error = np.linalg.norm(path - ref, axis=-1) * 1000
                    rows.append(dict(parent=seed, n=n, edit=menu[idx].label, hz=hz,
                                     rmse_mm=float(np.sqrt(np.mean(error**2))), max_frame_body_mm=float(error.max()),
                                     missed=sorted(truth.keys() - pairs.keys()), invented=sorted(pairs.keys() - truth.keys()),
                                     first_tick_deltas={f"{i}:{j}": pairs[i,j] - truth[i,j] for i,j in sorted(truth.keys() & pairs.keys())},
                                     reference_ms=1000*(middle-start), adaptive_ms=1000*(end-middle)))
    (output / "results.json").write_text(json.dumps(dict(pymunk=pymunk.version, munk2d=pymunk.chipmunk_version,
                                                         cases=rows), indent=2, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"world-solver-audit-v1"}\n')
    for hz in (1920, 3840):
        sub = [r for r in rows if r['hz'] == hz]
        errors = [r['rmse_mm'] for r in sub]
        shifts = [abs(d) for r in sub for d in r['first_tick_deltas'].values()]
        print(f"{hz} Hz, {len(sub)} edits: median/p95/max RMSE (mm) {np.quantile(errors, [.5,.95,1])}; "
              f"missed {sum(len(r['missed']) for r in sub)}, invented {sum(len(r['invented']) for r in sub)}, "
              f"max first-contact shift {max(shifts, default=0)} ticks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/world-solver-audit"))
    run(parser.parse_args().output)
