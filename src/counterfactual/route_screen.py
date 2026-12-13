"""Screen two-rate initial failures for an earlier approach, before any repair labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_repairs import _write
from .launch_opportunity import identify
from .launch_policy import choose_probe
from .paired_response import peaks
from .response_bank import _digest, _save_npz, _scene
from .world_engine import apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop


def hashes(names):
    return {name: _digest(Path(__file__).with_name(name + ".py")) for name in names}


def design(file):
    cfg = json.loads(file.read_text())
    spec = json.loads(Path(cfg["policy"]).read_text())
    training = Path(cfg["training"])
    bank = json.loads(training.read_text())["bank"]
    for key in ("inference", "goal_m", "tolerance", "reference_hz", "spread_floor_m", "alpha", "cost_units"):
        cfg[key] = spec[key]
    keys = (
        "inference",
        "goal_m",
        "reference_hz",
        "tolerance",
        "null_family_alpha",
        "observation_frames",
        "drift_m",
        "shrink_m",
        "unchanged_m",
        "seeds",
        "sizes",
    )
    if any(cfg[k] != bank[k] for k in keys):
        raise ValueError("Route study and fitted rank decoder need compatible settings")
    span = cfg["screen_limit"] * len(cfg["sizes"])
    if (
        cfg["evaluation_start"] < cfg["calibration_start"] + span
        or cfg["calibration_start"] < bank["evaluation_start"] + bank["screen_limit"] * len(bank["sizes"])
        or len(cfg["seeds"]) != len(cfg["scrambles"])
        or len(set(cfg["scrambles"])) != len(cfg["seeds"])
        or not 0 < cfg["calibration_per_size"] <= cfg["screen_limit"]
        or not 0 < cfg["equal_quota_per_size"] <= cfg["evaluation_per_size"] <= cfg["screen_limit"]
    ):
        raise ValueError("Invalid or overlapping route design")
    cfg["training_sha256"] = _digest(training)
    cfg["screen_sha256"] = hashes(
        (
            "route_screen",
            "response_bank",
            "launch_policy",
            "launch_opportunity",
            "launch_inference",
            "factor_inference",
            "collision_factors",
            "world_engine",
            "world_scenarios",
            "structural_repairs",
            "paired_response",
            "world_smc",
            "factor_repairs",
        )
    )
    return cfg


def _case(args):
    pid, n, cfg = args
    inf = cfg["inference"]
    world, probes, _, hidden = _scene(pid, n, inf)
    sigma = inf["sigma"]
    original = observe_world_drop(world, hidden, probes[0], pid + 1100000, sigma)
    initial = [float(peaks(original["clean_xy"]).mean())]
    if initial[0] < cfg["goal_m"]:
        other, _ = simulate_pymunk(apply_world_params(world, hidden), 3840)
        initial.append(float(peaks(other).mean()))
    eligible = max(initial) < cfg["goal_m"]
    record = {"parent": pid, "n": n, "initial_m": initial, "eligible": eligible, "flagged": False}
    if not eligible:
        return record, None
    base = original["obs_xy"]
    probe = choose_probe(world, probes, (probes[0], base), cfg)
    measured = observe_world_drop(world, hidden, probe, pid + 3900000, sigma)["obs_xy"]
    opportunities = [identify(world, e, xy, sigma) for e, xy in [(probes[0], base), (probe, measured)]]
    flags = [o.earlier for o in opportunities]
    record.update(
        flags=flags,
        flagged=any(flags),
        probe=probe.label,
        probe_calls=(len(probes) - 1) * inf["keep"],
    )
    return record, np.stack((base, measured)) if record["flagged"] else None


def verify_screen(rows, cfg, split):
    if {r["n"] for r in rows} != set(cfg["sizes"]):
        raise ValueError("Missing disk counts")
    for j, n in enumerate(cfg["sizes"]):
        first = cfg[split + "_start"] + j * cfg["screen_limit"]
        pool = [r for r in rows if r["n"] == n]
        if (
            [r["parent"] for r in pool] != list(range(first, first + len(pool)))
            or len(pool) > cfg["screen_limit"]
            or not pool[-1]["flagged"]
            or sum(r["flagged"] for r in pool) != cfg[split + "_per_size"]
        ):
            raise ValueError("Screen must stop at the specified number of flagged parents")
        for r in pool:
            initial = r["initial_m"]
            if (
                len(initial) != 1 + int(initial[0] < cfg["goal_m"])
                or r["eligible"] != (max(initial) < cfg["goal_m"])
                or r["flagged"] != (r["eligible"] and any(r["flags"]))
            ):
                raise ValueError("Screen eligibility mismatch")


def screen(cfg, output, split, workers):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "protocol.json"
    if (output / "results.json").exists():
        raise FileExistsError(output)
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Changed protocol, training or screen")
    if split == "evaluation" and not (output / "bounds.json").exists():
        raise ValueError("Freeze separate calibration before screening evaluation")
    if not manifest.exists():
        _write(manifest, cfg)
    folder = output / split
    obs = folder / "observations"
    obs.mkdir(parents=True, exist_ok=True)
    if (folder / "screen.json").exists():
        raise FileExistsError("This screening split has already finished")
    needed = cfg[split + "_per_size"]
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for j, n in enumerate(cfg["sizes"]):
            first = cfg[split + "_start"] + j * cfg["screen_limit"]
            cache = folder / f"screen-{n}.json"
            records = json.loads(cache.read_text()) if cache.exists() else []
            count = sum(r["flagged"] for r in records)
            while count < needed:
                if len(records) >= cfg["screen_limit"]:
                    raise ValueError(f"Shortfall of eligible flagged parents with {n} disks")
                batch = min(6 * workers, cfg["screen_limit"] - len(records))
                tasks = [(first + len(records) + k, n, cfg) for k in range(batch)]
                previous = count
                for record, xy in pool.map(_case, tasks):
                    if record["flagged"]:
                        dest = obs / f"{record['parent']}.npz"
                        _save_npz(dest, {"xy": xy})
                        record["observations_sha256"] = _digest(dest)
                        count += 1
                    records.append(record)
                    if count == needed:
                        break
                _write(cache, records)
                if count // 8 != previous // 8 or count == needed:
                    print(
                        f"{split} n={n} flagged {count}/{needed} of {len(records)} at {perf_counter() - start:.1f} s",
                        flush=True,
                    )
            rows.extend(records)
    verify_screen(rows, cfg, split)
    _write(folder / "screen.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/route-decisions.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/route-decisions"))
    parser.add_argument("--split", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    screen(design(args.config), args.output, args.split, args.workers)
