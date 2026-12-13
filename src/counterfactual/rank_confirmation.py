"""Fresh, paired verification of two frozen acceptance rules for the same ranked edit."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .factor_repairs import _write
from .launch_policy import choose_probe
from .paired_response import peaks
from .rank_policy import decide, export, prepare
from .repair_calibration import _decision_summary, _stratified_draws
from .response_bank import _digest, _eligible, _scene
from .response_study import _summary
from .route_screen import hashes
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import observe_world_drop


def thresholds(scores, cfg, bounds, alpha):
    """A strict comparison against the kth largest failure implements false_rank <= k."""
    result = {}
    for n in cfg["sizes"]:
        group = [r for r in scores if r["n"] == n]
        k = int((len(group) + 1) * alpha)
        if len(group) != cfg["failures_per_size"] or k < 1:
            raise ValueError("Need sufficient calibration parents per size")
        for seed in cfg["seeds"]:
            failed = []
            for row in group:
                forecast = row["runs"][str(seed)]["arms"]["conditional"]
                if row["worst_m"][forecast["winner"]] < cfg["goal_m"]:
                    failed.append(forecast["z"])
            q = bounds[f"{n}/{seed}/conditional"]["q"]
            failed.sort(reverse=True)
            if len(failed) < k or not 0 <= failed[k - 1] < q:
                raise ValueError("This paired search requires nested, nonnegative cutoffs")
            result[f"{n}/{seed}"] = {"original": q, "budget": failed[k - 1], "rank": k}
    return result


def protocol(config, source):
    study = json.loads(config.read_text())
    policy = export(source)
    bank = json.loads((source / "protocol.json").read_text())
    bounds = json.loads((source / "bounds.json").read_text())["bounds"]
    scores = json.loads((source / "calibration-scores.json").read_text())
    width = bank["screen_limit"] * len(bank["sizes"])
    if study["evaluation_start"] < max(bank["calibration_start"], bank["evaluation_start"]) + width:
        raise ValueError("Confirmation must follow the ranked study")
    if not 0 < study["failures_per_size"] <= study["screen_limit"]:
        raise ValueError("Need a positive cohort within the screening limit")
    return {
        **study,
        "sizes": bank["sizes"],
        "seeds": bank["seeds"],
        "goal_m": policy["goal_m"],
        "reference_hz": policy["reference_hz"],
        "inference": policy["inference"],
        "policy": policy,
        "cutoffs": thresholds(scores, bank, bounds, study["false_budget"]),
        "code_sha256": hashes(
            (
                "rank_confirmation",
                "rank_policy",
                "sparse_ranks",
                "lazy_ranks",
                "lazy_repair",
                "response_ranks",
                "receiver_sensor",
                "repair_calibration",
                *bank["source_sha256"],
            )
        ),
    }


def check(task):
    case, cfg, folder = task
    pid, n = case["parent"], case["n"]
    inf, policy = cfg["inference"], cfg["policy"]
    world, probes, menu, hidden = _scene(pid, n, inf)
    original = observe_world_drop(world, hidden, probes[0], pid + 1100000, inf["sigma"])
    history = [(probes[0], original["obs_xy"])]
    probe = choose_probe(world, probes, history[0], policy)
    obs = observe_world_drop(world, hidden, probe, pid + 3900000, inf["sigma"])
    history.append((probe, obs["obs_xy"]))
    runs, choices = [], {}
    for seed in cfg["seeds"]:
        cutoff = cfg["cutoffs"][f"{n}/{seed}"]
        settings = {**policy, "cutoffs": {str(n): cutoff["budget"]}}
        data = prepare(world, menu, history, settings, seed=seed)
        edits, decision = decide(world, data, settings)
        z = decision.get("score")
        accepted = z is not None and z > cutoff["budget"]
        selection = decision["selection"] if accepted else None
        if accepted:
            choices[selection] = edits
        costs = ("forecast_calls", "full_forecast_calls", "observed_calls", "ess", "omitted_mass")
        runs.append(
            {
                "seed": seed,
                "selection": selection,
                "z": z,
                "budget": accepted,
                "original": accepted and z >= cutoff["original"],
                **{key: decision[key] for key in costs},
            }
        )
    # All choices precede all labels. Identical commands share exact reference checks.
    ref = apply_world_params(world, hidden)
    checks = {}
    for i, edits in choices.items():
        paths = [
            [simulate_pymunk(apply_intervention(ref, e), hz)[0] for e in edits]
            for hz in policy["reference_hz"]
        ]
        checks[str(i)] = {"label": edits[0].label, "travel_m": peaks(np.stack(paths)).mean(-1).tolist()}
    probe_calls = (len(probes) - 1) * inf["keep"]
    row = {**case, "probe": probe.label, "probe_calls": probe_calls, "runs": runs, "checks": checks}
    _write(folder / f"{pid}.json", row)


def summarize(rows, cfg):
    status = {name: np.zeros((len(rows), len(cfg["seeds"]), 3), int) for name in ("original", "budget")}
    for i, row in enumerate(rows):
        for j, run in enumerate(row["runs"]):
            if run["budget"]:
                travel = np.asarray(row["checks"][str(run["selection"])]["travel_m"])
                label = [1, travel[:, 0].min() >= cfg["goal_m"], travel.min() >= cfg["goal_m"]]
                for name, values in status.items():
                    if run[name]:
                        values[i, j] = label
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    delta = 100 * (status["budget"] - status["original"]).mean(1)
    return {
        "parents": len(rows),
        "arms": {name: _decision_summary(s, indices) for name, s in status.items()},
        "verified_pp": _summary(delta[:, 2], indices),
        "false_pp": _summary(delta[:, 0] - delta[:, 2], indices),
        "joint_false_pct": _summary(
            100 * (status["budget"][:, :, 0] - status["budget"][:, :, 2]).mean(1), indices
        ),
        "calls": {
            k: sum(s[k] for r in rows for s in r["runs"]) for k in ("forecast_calls", "full_forecast_calls")
        },
    }


def run(config, source, output, workers):
    cfg = protocol(config, source)
    manifest, screen, folder = output / "protocol.json", output / "screen.json", output / "parents"
    if (output / "results.json").exists():
        raise FileExistsError(output)
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Changed confirmation protocol or code")
    if not manifest.exists():
        output.mkdir(parents=True, exist_ok=True)
        _write(manifest, cfg)
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if not screen.exists():
            _write(screen, _eligible(pool, cfg, "evaluation"))
        screened = json.loads(screen.read_text())
        cases = []
        for j, n in enumerate(cfg["sizes"]):
            first = cfg["evaluation_start"] + j * cfg["screen_limit"]
            group = [r for r in screened if r["n"] == n]
            eligible = [r for r in group if max(r["initial_m"]) < cfg["goal_m"]]
            if (
                [r["parent"] for r in group] != list(range(first, first + len(group)))
                or len(group) > cfg["screen_limit"]
                or len(eligible) != cfg["failures_per_size"]
                or eligible[-1] != group[-1]
            ):
                raise ValueError("Expected first eligible parents of each size")
            cases.extend(eligible)
        tasks = [(r, cfg, folder) for r in cases if not (folder / f"{r['parent']}.json").exists()]
        for i, _ in enumerate(pool.map(check, tasks), 1):
            if i % 12 == 0 or i == len(tasks):
                print(f"Verified {i}/{len(tasks)} new parents", flush=True)
    rows = [json.loads((folder / f"{r['parent']}.json").read_text()) for r in cases]
    if any(any(row[k] != case[k] for k in case) for row, case in zip(rows, cases, strict=True)):
        raise ValueError("Incomplete or mismatched confirmation cohort")
    stats = summarize(rows, cfg)
    _write(
        output / "results.json",
        {"protocol": cfg, "screen_sha256": _digest(screen), "rows": rows, "summary": stats},
    )
    _write(output / "report-kind.json", {"kind": cfg["protocol"]})
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rank-confirmation.json"))
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rank-confirmation"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.source, args.output, args.workers)
