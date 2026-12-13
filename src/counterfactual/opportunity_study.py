"""A held-out test of physically nullable first-contact windows."""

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
from .launch_inference import _basis, _free, _impact
from .launch_integration_study import FIELDS, crps
from .launch_opportunity import identify, resolve
from .repair_calibration import _stratified_draws
from .structural_repairs import make_layout
from .world_engine import apply_intervention, apply_world_params
from .world_scenarios import sample_world_params

RULES = ("turn", "nullable", "censor", "first")


def _audit(flight, target, clean, nullable, contacts):
    """Check a selected window, including geometry at the true launch.

    The audit deliberately runs before any posterior-based fallback. Invalid
    non-nullable fits count as errors without assigning them fake distances.
    """
    g, d, e, mu = target
    ticks = 32 * np.arange(len(flight.xy))
    path = _free(flight, ticks, g, d, 1920)
    surface = flight.surface
    contact = None
    valid = True
    if surface is not None:
        t, normal, tangent, vn, incoming, slip, ok = _impact(flight, np.array([g]), np.array([d]), 1920)
        valid = bool(ok[0]) or nullable
        if ok[0] and t[0] <= ticks[-1]:
            contact = int(t[0])
            jn = -incoming - e * surface.material.restitution * vn
            jt = np.minimum(abs(slip) / 3, surface.material.friction * mu * np.maximum(jn, 0))
            gain, _ = _basis(np.maximum(0, ticks - contact), d, 1920)
            path += gain[:, None] * (jn * normal - jt * np.sign(slip) * tangent)
    error = np.linalg.norm(path - clean[: len(path), 0], axis=-1).max(initial=0) * 1000
    first = next(
        (c for c in contacts if 0 in (c["disk"], c["other"]) and c["first"] <= (len(ticks) - 1) * 32), None
    )
    return {
        "surface": surface.id if surface else None,
        "frames": len(flight.xy),
        "first_true": first,
        "fit_tick": contact,
        "peak_mm": float(error) if valid else None,
        "exception": bool(not valid or error > 1),
    }


def _experiment(task):
    pid, n, cfg = task
    policy = cfg["inference"]
    prior, sigma = policy["prior"], policy["sigma"]
    world, probes, _ = make_layout(pid, n)
    hidden = sample_world_params(np.random.default_rng(pid + 777000), n, prior)
    target = hidden.to_vector(False)[[0, 1, 3, 4]]
    spans = np.array([np.ptp(prior[key]) for key in FIELDS])
    observations, results = [], []
    for j, edit in enumerate((probes[0], probes[1 + pid % (len(probes) - 1)])):
        ref = apply_intervention(apply_world_params(world, hidden), edit)
        path, _, contacts = trace_reference(ref, 1920)
        noisy = path + np.random.default_rng(pid + 1100000 + j).normal(0, sigma, size=path.shape)
        observations.append(identify(world, edit, noisy, sigma))
        window = observations[-1]
        arms = {}
        for rule in np.random.default_rng(pid + 100 * j).permutation(RULES):
            metrics = []
            for seed in cfg["seeds"]:
                start = perf_counter()
                posterior, hit = resolve(
                    observations, prior, sigma, mode=rule, seed=seed, count=cfg["samples"]
                )
                elapsed_ms = (perf_counter() - start) * 1000
                draws = posterior.sample(np.random.default_rng(pid), cfg["score_draws"])
                lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
                metrics.append(
                    {
                        "crps": (crps(draws, target) / spans).tolist(),
                        "covered": ((lo <= target) & (target <= hi)).astype(float).tolist(),
                        "hit_mass": hit.tolist(),
                        "frames": list(posterior.stops),
                        "fallback": posterior.fallback,
                        "ms": elapsed_ms,
                    }
                )
            audit = _audit(window.window(rule), target, path, rule in ("first", "nullable"), contacts)
            arms[str(rule)] = {"draws": metrics, "audit": audit}
        results.append(
            {
                "drops": j + 1,
                "action": edit.label,
                "earlier": window.earlier,
                "any_earlier": any(w.earlier for w in observations),
                "arms": arms,
            }
        )
    return {"parent": pid, "n": n, "releases": results}


def _paired(values, indices, selected):
    if not selected.any():
        return None
    counts = selected[indices].sum(1)
    totals = (values * selected)[indices].sum(1)
    return {
        "n": int(selected.sum()),
        "mean": float(values[selected].mean()),
        "ci95": np.quantile(totals[counts > 0] / counts[counts > 0], [0.025, 0.975]).tolist(),
    }


def summarize(rows, cfg):
    # Group within parent first. Each observed release enters the exception
    # count once. Each one/two-drop posterior is scored on the four parameters.
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    earlier = np.array([[r["earlier"] for r in row["releases"]] for row in rows])
    any_earlier = earlier.any(1)
    arms, scores = {}, {}
    for name in RULES:
        groups = [[r["arms"][name] for r in row["releases"]] for row in rows]

        def array(key, groups=groups):
            return np.array([[[s[key] for s in trial["draws"]] for trial in group] for group in groups])

        crps_values = array("crps")
        scores[name] = crps_values.mean(axis=(1, 2, 3))
        invalid = [g["audit"] for pair in groups for g in pair if g["audit"]["exception"]]
        arms[name] = {
            "score": float(scores[name].mean()),
            "by_seed": crps_values.mean(axis=(0, 1, 3)).tolist(),
            "by_drop": crps_values.mean(axis=(0, 2, 3)).tolist(),
            "parameter_crps": crps_values.mean(axis=(0, 1, 2)).tolist(),
            "coverage": array("covered").mean(axis=(0, 2)).tolist(),
            "median_ms": np.median(array("ms").mean(2), axis=0).tolist(),
            "fallback": array("fallback").mean(axis=(0, 2)).tolist(),
            "frames": float(np.mean([r["audit"]["frames"] for pair in groups for r in pair])),
            "exceptions": len(invalid),
            "infeasible": sum(r["peak_mm"] is None for r in invalid),
        }
    contrasts = {}
    for a, b in (
        ("first", "turn"),
        ("first", "nullable"),
        ("first", "censor"),
        ("nullable", "turn"),
        ("censor", "turn"),
    ):
        contrasts[f"{a}-{b}"] = {
            k: _paired(scores[a] - scores[b], indices, mask)
            for k, mask in [
                ("all", np.ones(len(rows), bool)),
                ("earlier", any_earlier),
                ("ordinary", ~any_earlier),
            ]
        }
    return {
        "parents": len(rows),
        "earlier_windows": int(earlier.sum()),
        "earlier_parents": int(any_earlier.sum()),
        "arms": arms,
        "paired": contrasts,
        "gate": contrasts["first-turn"]["all"]["ci95"][1] < 0,
    }


def _init(count, seeds):
    torch.set_num_threads(1)
    for seed in seeds:
        _design(count, seed)


def run(config, output, workers):
    cfg = json.loads(config.read_text())
    settings = json.loads(Path(cfg["settings"]).read_text())["inference"]
    cfg["inference"] = {k: settings[k] for k in ("prior", "sigma")}
    cfg["source_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
        for name in (
            "opportunity_study",
            "launch_opportunity",
            "conditional_launch",
            "launch_inference",
            "contact_replay",
            "launch_integration_study",
            "structural_repairs",
            "world_engine",
            "world_scenarios",
            "repair_calibration",
            "factor_training",
        )
    }
    cache = output / "parents"
    cache.mkdir(parents=True, exist_ok=True)
    protocol = output / "protocol.json"
    if (output / "results.json").exists():
        raise FileExistsError(output)
    if protocol.exists() and cfg != json.loads(protocol.read_text()):
        raise ValueError("Different code or protocol. Use an empty folder.")
    _write(protocol, cfg)
    start = perf_counter()
    pending = [(pid, n, cfg) for pid, n in cohort(cfg) if not (cache / f"{pid}.json").exists()]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(cfg["samples"], cfg["seeds"])
    ) as pool:
        for i, row in enumerate(pool.map(_experiment, pending), 1):
            _write(cache / f"{row['parent']}.json", row)
            if i % 80 == 0:
                print(f"{i}/{len(pending)} in {perf_counter() - start:.1f} s", flush=True)
    rows = [json.loads((cache / f"{pid}.json").read_text()) for pid, _ in cohort(cfg)]
    summary = summarize(rows, cfg)
    _write(output / "results.json", {"protocol": cfg, "workers": workers, "summary": summary, "rows": rows})
    _write(output / "report-kind.json", {"kind": cfg["protocol"]})
    print(summary["paired"]["first-turn"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/contact-opportunity.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/contact-opportunity"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.config, args.output, args.workers)
