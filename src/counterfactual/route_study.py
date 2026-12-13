"""Test selective continuation on fresh worlds and resample the sparse paired differences."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .conditional_launch import _design
from .contact_replay import trace_reference
from .factor_repairs import _write
from .factor_training import cohort
from .launch_inference import _impact
from .launch_integration_study import FIELDS, crps
from .launch_opportunity import identify, resolve
from .route_update import continue_launch
from .structural_repairs import make_layout
from .world_engine import apply_intervention, apply_world_params
from .world_scenarios import observe_world_drop, sample_world_params

ARMS = ("nullable", "twice", "turn", "first", "hard", "continued")


def _fit(windows, cfg, pid, stage):
    prior, sigma = cfg["prior"], cfg["sigma"]
    trials = []
    for s, seed in enumerate(cfg["seeds"]):
        models, elapsed = {}, {}
        for method in np.random.default_rng(pid + stage * 100000 + s).permutation(
            ("nullable", "twice", "turn", "continued")
        ):
            start = perf_counter()
            if method == "continued":
                fit = continue_launch(windows, prior, sigma, seed=seed, count=cfg["samples"])
                models.update(first=fit.short, hard=fit.hard, continued=fit.continued)
            else:
                mode = "turn" if method == "turn" else "nullable"
                count = cfg["samples"] * (2 if method == "twice" else 1)
                models[str(method)] = resolve(windows, prior, sigma, mode=mode, seed=seed, count=count)[0]
            elapsed[str(method)] = (perf_counter() - start) * 1000
        trials.append(
            (
                models,
                {
                    "ms": elapsed,
                    "probabilities": fit.probabilities.tolist(),
                    "routes": fit.routes.tolist(),
                    "indices": list(fit.indices),
                    "extra": fit.extra_points,
                    "fallback": fit.fallback,
                },
            )
        )
    return trials


def _score(trials, cfg, pid, target):
    spans = np.array([np.ptp(cfg["prior"][key]) for key in FIELDS])
    rows = []
    for models, info in trials:
        scores = {}
        for key, law in models.items():
            samples = law.sample(np.random.default_rng(pid), cfg["score_draws"])
            scores[key] = (crps(samples, target) / spans).tolist()
        rows.append({**info, "scores": scores})
    return rows


def _parent(pid, n, cfg):
    w, probes, _ = make_layout(pid, n)
    hidden = sample_world_params(np.random.default_rng(pid + 777000), n, cfg["prior"])
    target = hidden.to_vector(False)[[0, 1, 3, 4]]
    actions = (probes[0], probes[1 + pid % (len(probes) - 1)])
    drops = [
        observe_world_drop(w, hidden, edit, pid + 1100000 + j, cfg["sigma"]) for j, edit in enumerate(actions)
    ]
    windows = [identify(w, e, drop["obs_xy"], cfg["sigma"]) for e, drop in zip(actions, drops, strict=True)]
    # No opportunity in either release means the methods have exactly the
    # same output. Do not spend further computation on that zero contrast.
    result = {"parent": pid, "n": n, "flags": [o.earlier for o in windows]}
    if not any(result["flags"]):
        return result
    result["runs"] = []
    result["contacts"] = []
    for stage in (1, 2):
        fits = _fit(windows[:stage], cfg, pid, stage)
        result["runs"].append(_score(fits, cfg, pid, target))
    # The clean state and the callback stream never enter identify or _fit.
    for j, o in enumerate(windows):
        if not o.earlier:
            result["contacts"].append(None)
            continue
        scene = apply_intervention(apply_world_params(w, hidden), actions[j])
        path, _, spans = trace_reference(scene, 1920)
        np.testing.assert_allclose(path, drops[j]["clean_xy"], rtol=0, atol=1e-12)
        candidate = o.candidate
        end = 32 * (len(candidate.xy) - 1)
        event = next((r for r in spans if 0 in (r["disk"], r["other"]) and r["first"] <= end), None)
        tick, *_, valid = _impact(candidate, target[:1], target[1:2], 1920)
        result["contacts"].append(
            {
                "index": j,
                "surface": candidate.surface.id,
                "next": o.baseline.surface.id,
                "actual": event,
                "hit": bool(event and event["surface"] == candidate.surface.id),
                "true_tick": int(tick[0]) if valid[0] and tick[0] <= end else None,
            }
        )
    return result


def sparse_bootstrap(rows, cfg):
    """Whole-parent bootstrap with one exact multinomial cell for all zero rows.

    Output columns follow the order of the exposed parents, even if the input
    was shuffled. Collapsing equal contributions changes no bootstrap law.
    """
    rng = np.random.default_rng(62327)
    sizes = np.array([r["n"] for r in rows])
    exposed = np.array([any(r["flags"]) for r in rows])
    total = cfg["bootstrap_draws"]
    if not exposed.any():
        raise ValueError("No exposed parents for a conditional comparison")
    counts = np.empty((total, exposed.sum()), dtype=np.int32)
    for size in np.unique(sizes):
        n = int((sizes == size).sum())
        which = np.flatnonzero(sizes[exposed] == size)
        k = len(which)
        prob = np.r_[np.ones(k), n - k] / n
        counts[:, which] = rng.multinomial(n, prob, size=total)[:, :k]
    return counts


def _effects(delta, counts, n, all_parents):
    numerator = counts @ delta
    volume = counts.sum(1)
    nonempty = volume > 0

    def estimate(point, draws):
        return {"mean": float(point), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}

    out = {"exposed": estimate(np.mean(delta), numerator[nonempty] / volume[nonempty])}
    if all_parents:
        out["all"] = estimate(delta.sum() / n, numerator / n)
    return out


def summarize(rows, cfg):
    included = [r for r in rows if any(r["flags"])]
    counts = sparse_bootstrap(rows, cfg).astype(float)
    scores, results = {}, {}
    for name in ARMS:
        scores[name] = np.array(
            [[[trial["scores"][name] for trial in runs] for runs in r["runs"]] for r in included]
        )
        vals = scores[name]
        results[name] = {
            "mean": float(vals.mean()),
            "by_drop": vals.mean((0, 2, 3)).tolist(),
            "by_seed": vals.mean((0, 1, 3)).tolist(),
            "by_parameter": vals.mean((0, 1, 2)).tolist(),
        }
        if name not in ("first", "hard"):
            times = np.array([[[s["ms"][name] for s in rs] for rs in r["runs"]] for r in included])
            results[name]["median_ms"] = np.median(times.mean(2), axis=0).tolist()
    deltas = {}
    for other in ("nullable", "turn", "twice", "first", "hard"):
        d = (scores["continued"] - scores[other]).mean(axis=(1, 2, 3))
        deltas["continued-" + other] = _effects(d, counts, len(rows), other in ("nullable", "first", "hard"))
    return {
        "parents": len(rows),
        "exposed": len(included),
        "flagged": sum(sum(r["flags"]) for r in rows),
        "hits": sum(c["hit"] for r in included for c in r["contacts"] if c),
        "gate": deltas["continued-nullable"]["all"]["ci95"][1] < 0,
        "exposed_scores": results,
        "paired": deltas,
    }


def _chunk(task):
    block, items, cfg = task
    return block, [_parent(pid, n, cfg) for pid, n in items]


def _init(count, seeds):
    torch.set_num_threads(1)
    for seed in seeds:
        for points in (count, 2 * count):
            _design(points, seed)


def run(config, output, workers):
    cfg = json.loads(config.read_text())
    policy = json.loads(Path(cfg["settings"]).read_text())["inference"]
    cfg.update(prior=policy["prior"], sigma=policy["sigma"])
    cfg["source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
        for name in (
            "route_update",
            "route_study",
            "launch_opportunity",
            "conditional_launch",
            "launch_inference",
            "contact_replay",
            "launch_integration_study",
            "structural_repairs",
            "world_engine",
            "world_scenarios",
            "factor_training",
            "factor_repairs",
        )
    }
    cache = output / "blocks"
    cache.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if (output / "results.json").exists():
        raise FileExistsError(output)
    if protocol.exists() and cfg != json.loads(protocol.read_text()):
        raise ValueError("Changed protocol or code")
    _write(protocol, cfg)
    parents = cohort(cfg)
    blocks = [(i, parents[i : i + 24], cfg) for i in range(0, len(parents), 24)]
    tasks = [b for b in blocks if not (cache / f"{b[0]}.json").exists()]
    start = perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(cfg["samples"], cfg["seeds"])
    ) as pool:
        for i, (key, records) in enumerate(pool.map(_chunk, tasks), 1):
            _write(cache / f"{key}.json", records)
            if i % 10 == 0:
                print(f"{i}/{len(tasks)} blocks in {perf_counter() - start:.1f} s", flush=True)
    rows = [row for i, _, _ in blocks for row in json.loads((cache / f"{i}.json").read_text())]
    if [(r["parent"], r["n"]) for r in rows] != parents:
        raise ValueError("Incorrect cohort or corrupt cache")
    summary = summarize(rows, cfg)
    _write(output / "results.json", {"protocol": cfg, "workers": workers, "summary": summary, "rows": rows})
    _write(output / "report-kind.json", {"kind": cfg["protocol"]})
    print(summary["gate"], summary["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/contact-continuation-law.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/contact-continuation-law"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)
