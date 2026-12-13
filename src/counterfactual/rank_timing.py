"""Paired wall times with real physics and one shared set of seed-zero world draws.

The first eligible scenes of each size are chosen by ID before examining
actions or outcomes. All six orders rotate within each size. The direct
comparator batches the full menu into a single rollout call.
"""

import argparse
import json
import platform
from itertools import permutations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .factor_repairs import _write
from .launch_policy import choose_probe
from .paired_response import peaks, same_paths
from .rank_policy import decide, export, prepare
from .rank_study import choose
from .response_bank import _digest, _scene
from .response_ranks import encode
from .route_screen import hashes
from .world_scenarios import observe_world_drop
from .world_smc import rollout_world_posterior


def exhaustive(world, data, policy):
    """Batched full decision with the same eight draws, all offsets and identical tiebreak."""
    y = rollout_world_posterior(world, data.edits, data.theta, data.weights, len(data.weights))["paths"]
    same = same_paths(data.original[:, None], y, policy["unchanged_m"])
    rep = encode(
        data.commands,
        data.weights,
        peaks(data.original),
        peaks(y),
        data.measured,
        same,
        shrink_m=policy["shrink_m"],
        drift_m=policy["drift_m"],
    )
    law = rep.predict(policy["coefficient"])
    return choose(data.commands, law, policy["goal_m"], policy["spread_floor_m"])


ORDERS = tuple(permutations(("lazy", "offset", "full")))


def compare(pid, n, policy, order):
    inf = policy["inference"]
    world, probes, commands, hidden = _scene(pid, n, inf)
    original = observe_world_drop(world, hidden, probes[0], pid + 1100000, inf["sigma"])
    history = [(probes[0], original["obs_xy"])]
    start = perf_counter()
    probe = choose_probe(world, probes, history[0], policy)
    probe_s = perf_counter() - start
    obs = observe_world_drop(world, hidden, probe, pid + 3900000, inf["sigma"])
    history.append((probe, obs["obs_xy"]))
    start = perf_counter()
    prepared = prepare(world, commands, history, policy)
    setup_s = perf_counter() - start
    elapsed = {}
    for method in order:
        start = perf_counter()
        if method == "full":
            full = exhaustive(world, prepared, policy)
        elif method == "offset":
            _, offset = decide(world, prepared, policy, whole_offset=True)
        else:
            _, lazy = decide(world, prepared, policy)
        elapsed[method] = perf_counter() - start
    accepted = full["z"] >= policy["cutoffs"][str(n)]
    winner = full["winner"] if accepted else None
    if winner != lazy["selection"] or winner != offset["selection"]:
        raise ArithmeticError("Different proposals from matched worlds")
    if accepted:
        for decision in (lazy, offset):
            np.testing.assert_allclose(decision["score"], full["z"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(decision["mass"], full["distribution"].p[winner], atol=1e-10, rtol=0)
    return {
        "parent": pid,
        "n": n,
        "probe": probe.label,
        "order": order,
        "selection": winner,
        "z": full["z"],
        "setup_s": setup_s,
        "probe_s": probe_s,
        "search_s": elapsed,
        "total_s": {k: t + probe_s + setup_s for k, t in elapsed.items()},
        "queried": lazy["queried_pairs"],
        "calls": {
            "probe": (len(probes) - 1) * inf["keep"],
            "setup": lazy["observed_calls"],
            "lazy": lazy["forecast_calls"],
            "offset": offset["forecast_calls"],
            "full": lazy["full_forecast_calls"],
        },
    }


def summarize(rows):
    result = {}
    for field in ("total_s", "search_s"):
        a, b, c = [np.array([r[field][m] for r in rows]) for m in ("full", "lazy", "offset")]
        result[field] = {
            k: np.quantile(values, [0.5, 0.95]).tolist()
            for k, values in (
                ("full", a),
                ("lazy", b),
                ("offset", c),
                ("paired_ratio", a / b),
                ("offset_ratio", c / b),
            )
        }
        result[field]["faster"] = int((b < a).sum())
        result[field]["faster_than_offset"] = int((b < c).sum())
    result["matched"] = len(rows)
    result["calls"] = {
        k: sum(row["calls"][k] for row in rows) for k in ("probe", "setup", "full", "offset", "lazy")
    }
    return result


def run(source, audit, output, per_size):
    if per_size <= 0 or per_size % len(ORDERS):
        raise ValueError("Use a positive multiple of six for counterbalancing")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("results.json", "report-kind.json")):
        raise FileExistsError(output)
    policy = export(source)
    study = json.loads((source / "results.json").read_text())
    trace = json.loads((audit / "results.json").read_text())
    if trace["split"] != "evaluation" or trace["study_sha256"] != _digest(source / "results.json"):
        raise ValueError("Require the corresponding evaluation audit")
    checks = {r["parent"]: r for r in trace["rows"]}
    sizes = study["protocol"]["sizes"]
    groups = [
        sorted((r for r in study["rows"] if r["n"] == n), key=lambda r: r["parent"])[:per_size] for n in sizes
    ]
    if any(len(g) < per_size for g in groups) or study["protocol"]["seeds"][0] != 0:
        raise ValueError("Need enough held-out parents with seed zero")
    torch.set_num_threads(1)
    rows = []
    for j, block in enumerate(zip(*groups, strict=True)):
        for k, row in enumerate(block):
            pid = row["parent"]
            timing = compare(pid, row["n"], policy, ORDERS[(k + j) % len(ORDERS)])
            entry = checks[pid]["runs"][0]
            archived = row["runs"]["0"]["arms"]["conditional"]
            if (
                timing["probe"] != row["probe"]
                or timing["selection"] != entry["winner"]
                or [list(pair) for pair in timing["queried"]] != entry["cone"]["queried"]
                or timing["calls"]["offset"] != entry["offset_calls"]
            ):
                raise ArithmeticError("Live decision differs from archived search")
            np.testing.assert_allclose(timing["z"], archived["z"], atol=1e-9, rtol=0)
            rows.append(timing)
            print(pid, timing["total_s"], flush=True)
    record = {
        "policy": policy,
        "source_sha256": {str(p): _digest(p / "results.json") for p in (source, audit)},
        "code_sha256": hashes(
            (
                "rank_policy",
                "rank_timing",
                "lazy_ranks",
                "sparse_ranks",
                "lazy_repair",
                "world_smc",
                "world_engine",
            )
        ),
        "system": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
            "threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "rows": rows,
        "summary": summarize(rows),
    }
    _write(output / "results.json", record)
    _write(output / "report-kind.json", {"kind": "rank-timing-v1"})
    print(record["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--audit", type=Path, default=Path("artifacts/sparse-audit"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rank-timing"))
    parser.add_argument("--per-size", type=int, default=6)
    args = parser.parse_args()
    run(args.source, args.audit, args.output, args.per_size)
