"""Verify decision-equivalent early stopping on a frozen two-bumper study."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_inference import encode_evidence, infer_factors
from .factor_repairs import _commands, command_statistics
from .lazy_repair import replay_means, select_lazy
from .structural_repairs import make_layout, travel
from .world_scenarios import observe_world_drop, sample_world_params
from .world_smc import compress_world_particles, rollout_world_posterior


def _frozen(source, data):
    policy = data["protocol"]
    goal, floor = policy["goal_m"], policy["spread_floor_m"]
    for row in data["rows"]:
        record = json.loads((source / "evaluation" / f"{row['parent']}.json").read_text())
        runs = {}
        for seed, arms in record["predictions"].items():
            for arm, values in arms.items():
                q = data["bounds"][f"{row['n']}/{seed}/{arm}"]["selected"]
                for rule, threshold in (("selected", q), ("joint", 0.0)):
                    decision = replay_means(record["commands"], values, goal, floor, threshold)
                    target = row["runs"][seed][arm]["choices"][rule]
                    if decision.choice != target:
                        raise ArithmeticError(f"Replay changed {row['parent']} {seed} {arm} {rule}")
                    runs[f"{seed}/{arm}/{rule}"] = len(decision.queried)
        yield {"parent": row["parent"], "n": row["n"], "full": row["offsets"], "requested": runs}


def _benchmark(args):
    """Regenerate one bank, then time both decoders in alternating order."""
    source, policy, row, threshold, reverse = args
    pid, n = row["parent"], row["n"]
    cfg = policy["inference"]
    record = json.loads((source / "evaluation" / f"{pid}.json").read_text())
    world, probes, candidates = make_layout(pid, n)
    edits, commands = _commands(world, candidates, policy)
    if commands != record["commands"]:
        raise ValueError("Candidate order changed")
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    probe = next(e for e in probes if e.label == row["probe"])
    obs = [
        (e, observe_world_drop(world, truth, e, pid + offset, cfg["sigma"])["obs_xy"])
        for e, offset in [(probes[0], 1100000), (probe, 3900000)]
    ]
    evidence = encode_evidence(world, obs, cfg)
    theta, w, _ = infer_factors(world, obs, evidence, None, cfg, pid + 8000000, correct=True)
    theta, w = compress_world_particles(theta, w, cfg["keep"])
    target = row["runs"]["0"]["launch_is"]["choices"]["selected"]
    goal, floor = policy["goal_m"], policy["spread_floor_m"]

    def batch(subset):
        return travel(rollout_world_posterior(world, subset, theta, w, len(w))["paths"])

    def lazy():
        return select_lazy(commands, lambda i: batch([edits[i]])[:, 0], w, goal, floor, threshold)

    times = {}
    for mode in ("lazy", "full") if reverse else ("full", "lazy"):
        start = perf_counter()
        if mode == "full":
            values = batch(edits)
        else:
            fast = lazy()
        times[mode] = 1000 * (perf_counter() - start)
    stats = command_statistics(values, w, [c["span"] for c in commands], floor, goal)
    for name, actual in stats.items():
        np.testing.assert_allclose(
            actual, record["predictions"]["0"]["launch_is"][name], atol=1e-11, rtol=1e-11
        )
    plain = select_lazy(commands, lambda i: values[:, i], w, goal, floor, threshold, dual=False)
    if fast.choice != target or plain.choice != target:
        raise ArithmeticError("Early exit changed decision")
    return {
        "parent": pid,
        "n": n,
        "full": len(edits),
        "mean": len(plain.queried),
        "dual": len(fast.queried),
        "decision": target,
        "ms": times,
        "first": "lazy" if reverse else "full",
        "particles": len(w),
    }


def run(source, output, workers, count):
    data = json.loads((source / "results.json").read_text())
    policy = data["protocol"]
    if not 1 <= count <= policy["failures_per_size"]:
        raise ValueError("Invalid number of timing parents")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output)
    cached = list(_frozen(source, data))
    counts = Counter()
    tasks = []
    for row in data["rows"]:
        n = row["n"]
        if counts[n] < count:
            q = data["bounds"][f"{n}/0/launch_is"]["selected"]
            tasks.append((source, policy, row, q, bool(counts[n] % 2)))
            counts[n] += 1
    print(f"Matched {sum(len(r['requested']) for r in cached)} archived decisions", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        bench = []
        for i, r in enumerate(pool.map(_benchmark, tasks), 1):
            bench.append(r)
            if i % 8 == 0:
                print(f"Timed {i}/{len(tasks)}", flush=True)
    summary = {
        "full": sum(r["full"] for r in bench),
        "mean": sum(r["mean"] for r in bench),
        "dual": sum(r["dual"] for r in bench),
        "median_full_ms": float(np.median([r["ms"]["full"] for r in bench])),
        "median_dual_ms": float(np.median([r["ms"]["lazy"] for r in bench])),
        "paired_speedup": float(np.median([r["ms"]["full"] / r["ms"]["lazy"] for r in bench])),
    }
    result = {
        "workers": workers,
        "per_size": count,
        "summary": summary,
        "cached": cached,
        "bench": bench,
        "source_sha256": hashlib.sha256((source / "results.json").read_bytes()).hexdigest(),
        "code_sha256": {
            k: hashlib.sha256(Path(__file__).with_name(k + ".py").read_bytes()).hexdigest()
            for k in ("lazy_repair", "lazy_study")
        },
    }
    (output / "results.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"lazy-repair-v1"}\n')
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/factor-repairs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/lazy-repair"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-size", type=int, default=16)
    args = parser.parse_args()
    run(args.source, args.output, args.workers, args.per_size)
