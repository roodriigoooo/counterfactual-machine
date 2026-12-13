"""Independent, matched-budget check of contact learning against calibrated momentum."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .collision_factors import momentum_potentials, ratio_grid
from .factor_inference import encode_evidence, infer_factors
from .factor_study import load_models
from .factor_training import _examples, _pack, cohort
from .predictive_study import _score
from .predictive_weights import weight_basis
from .structural_repairs import make_layout
from .world_engine import apply_intervention, apply_world_params, simulate_pymunk
from .world_scenarios import (
    _geometry_valid,
    generate_cascade_world,
    observe_world_drop,
    sample_world_params,
)
from .world_smc import rollout_world_posterior


class CalibratedMomentum:
    """Allow the impulse-noise scale and confidence in an isolated impact to vary."""

    def __init__(self, config, scale, trust):
        self.bounds = config["mass_bounds"]
        self.sigma = config["sigma"] * scale
        self.prior = ratio_grid(self.bounds)[1]
        self.trust = trust

    def __call__(self, windows):
        q = momentum_potentials(dict(enumerate(windows.numpy())), self.bounds, self.sigma)
        return torch.from_numpy((1 - self.trust) * self.prior + self.trust * np.stack(list(q.values())))


def _fit(spec, cfg, workers):
    """Use the same detected small-world pairs, orderings and bin labels as the edge heads."""
    matrices = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for split in ("fit", "val"):
            tasks = [(i, n, cfg) for i, n in cohort(cfg[split])]
            (x, y), stats = _pack(list(pool.map(_examples, tasks)), cfg["mass_bounds"])
            base = ratio_grid(cfg["mass_bounds"])[1][y.numpy()]
            scores = []
            for scale in spec["noise_multipliers"]:
                raw = CalibratedMomentum(cfg, scale, 1)(x).numpy()[np.arange(len(y)), y.numpy()]
                for trust in spec["trust"]:
                    nll = -np.log((1 - trust) * base + trust * raw).mean()
                    scores.append({"scale": scale, "trust": trust, "nll": float(nll)})
            matrices[split] = {"stats": stats, "loss": scores}
    index = int(np.argmin([x["nll"] for x in matrices["fit"]["loss"]]))
    return {
        **matrices,
        "selected": matrices["fit"]["loss"][index],
        "val_nll": matrices["val"]["loss"][index]["nll"],
    }


def _init(manifest, calibration):
    global CFG, HEADS, RULE, ROBUST
    torch.set_num_threads(1)
    RULE = manifest
    CFG, _, HEADS, _ = load_models(Path(manifest["config"]["directory"]))
    setting = calibration["selected"]
    ROBUST = CalibratedMomentum(CFG, setting["scale"], setting["trust"])


def _scene(pid, n, group):
    if group == "one_drop":
        world, menu = generate_cascade_world(pid, n)
        return world, menu[:1], [menu[i] for i in CFG["scored_indices"]]
    world, probes, candidates = make_layout(pid, n)
    j = int(np.random.default_rng(2600000 + pid).integers(1, len(probes)))
    return (
        world,
        [probes[0], probes[j]],
        [e for e in candidates if _geometry_valid(apply_intervention(world, e))],
    )


def _parent(task):
    pid, n, group = task
    world, observed, edits = _scene(pid, n, group)
    if not edits or set(edits) & set(observed):
        raise ValueError("Require an unseen action set")
    truth = sample_world_params(np.random.default_rng(pid + 777000), n, CFG["prior"])
    obs = [
        (e, observe_world_drop(world, truth, e, pid + offset, CFG["sigma"])["obs_xy"])
        for e, offset in zip(observed, (1100000, 3900000))
    ]
    evidence = encode_evidence(world, obs, CFG)
    rows = {}
    k = CFG["keep"]
    for s, models in HEADS.items():
        seed = pid + RULE["config"]["seed_offset"] + 100000 * s
        alpha = RULE["models"][str(s)]["stack"]["coefficients"]
        forecasts = {}
        for arm, head in (
            ("momentum", "momentum"),
            ("calibrated", ROBUST),
            ("edge", models["edge"]),
            ("adversarial", models["adversarial"]),
        ):
            theta, w, _ = infer_factors(world, obs, evidence, head, CFG, seed, correct=False)
            fitted = rollout_world_posterior(world, observed, theta, w, k)
            basis = weight_basis(
                fitted["paths"],
                np.stack([x for _, x in obs]),
                evidence.launch.stops,
                RULE["config"]["bandwidths_m"],
            )
            forecasts[arm] = (
                rollout_world_posterior(world, edits, theta, w, k),
                basis @ alpha,
                basis.mean(1),
            )
        if not rows:
            ref = apply_world_params(world, truth)
            paths, pairs = zip(*(simulate_pymunk(apply_intervention(ref, e)) for e in edits))
            reference = np.stack(paths)
            fine = np.stack([simulate_pymunk(apply_intervention(ref, e), 3840)[0] for e in edits])
        rows[str(s)] = {
            arm: {
                "stack": _score(ro, stack, reference, fine, pairs),
                "equal": _score(ro, equal, reference, fine, pairs),
            }
            for arm, (ro, stack, equal) in forecasts.items()
        }
    return {
        "parent": pid,
        "n": n,
        "group": group,
        "runs": rows,
        "observed": [e.label for e in observed],
        "edits": [e.label for e in edits],
        "windows": len(evidence.windows),
    }


def summarize(rows, draws):
    rng = np.random.default_rng(120537)
    groups = sorted({(r["n"], r["group"]) for r in rows})
    indices = [np.flatnonzero([(r["n"], r["group"]) == key for r in rows]) for key in groups]
    boot = np.column_stack([rng.choice(ix, (draws, len(ix))) for ix in indices])
    cells = next(iter(rows[0]["runs"].values()))
    values = {
        f"{arm}_{rule}": {
            metric: np.array([[s[arm][rule][metric] for s in row["runs"].values()] for row in rows])
            for metric in scores
        }
        for arm, variants in cells.items()
        for rule, scores in variants.items()
    }

    def bound(x):
        v = x.mean(1)
        return {
            "mean": float(v.mean()),
            "ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
            "per_seed": x.mean(0).tolist(),
        }

    pairs = {}
    for rule in ("stack", "equal"):
        for a, b in (("edge", "momentum"), ("edge", "calibrated"), ("adversarial", "edge")):
            a, b = f"{a}_{rule}", f"{b}_{rule}"
            pairs[f"{a}-{b}"] = {metric: bound(x - values[b][metric]) for metric, x in values[a].items()}
    return {
        "parents": len(rows),
        "arms": {arm: {k: float(v.mean()) for k, v in scores.items()} for arm, scores in values.items()},
        "paired": pairs,
    }


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
    tmp.replace(path)


def run(config, output, workers, fit_only=False):
    spec = json.loads(config.read_text())
    path = Path(spec["predictive"]) / "training.json"
    manifest = json.loads(path.read_text())
    cfg, _, _, hashes = load_models(Path(manifest["config"]["directory"]))
    if cfg != manifest["config"]["inference"]:
        raise ValueError("Frozen controls changed")
    seen = {
        pid
        for split in (
            cfg["fit"],
            cfg["val"],
            cfg["development"],
            cfg["test"],
            manifest["config"]["test"],
            manifest["config"]["transfer"],
        )
        for pid, _ in cohort(split)
    }
    tasks = []
    for group in ("one_drop", "two_drops"):
        for pid, n in cohort(spec[group]):
            if pid in seen or n in cfg["fit"]["sizes"]:
                raise ValueError("Require fresh larger scenes")
            seen.add(pid)
            tasks.append((pid, n, group))
    cache = output / "parents"
    cache.mkdir(exist_ok=True, parents=True)
    protocol = {
        **spec,
        "weights": hashes,
        "fit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_sha256": {
            k: hashlib.sha256(Path(__file__).with_name(k + ".py").read_bytes()).hexdigest()
            for k in (
                "collision_factors",
                "factor_study",
                "factor_training",
                "factor_inference",
                "launch_inference",
                "world_smc",
                "world_engine",
                "world_scenarios",
                "structural_repairs",
                "predictive_study",
                "predictive_weights",
                "edge_confirmation",
            )
        },
    }
    previous = output / "protocol.json"
    if previous.exists() and json.loads(previous.read_text()) != protocol:
        raise ValueError("Changed experiment")
    if (output / "results.json").exists():
        raise FileExistsError(output)
    _save(previous, protocol)
    tuning = output / "momentum.json"
    if not tuning.exists():
        _save(tuning, _fit(spec, cfg, workers))
    calibration = json.loads(tuning.read_text())
    print(calibration["selected"], "validation", calibration["val_nll"], flush=True)
    if fit_only:
        return
    start = perf_counter()
    pending = [t for t in tasks if not (cache / f"{t[0]}.json").exists()]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init, initargs=(manifest, calibration)
    ) as pool:
        for i, row in enumerate(pool.map(_parent, pending), 1):
            _save(cache / f"{row['parent']}.json", row)
            if i % 24 == 0 or i == len(pending):
                print(f"{i}/{len(pending)} in {perf_counter() - start:.1f} s", flush=True)
    rows = [json.loads((cache / f"{t[0]}.json").read_text()) for t in tasks]
    summary = {
        g: summarize([r for r in rows if g == "both" or r["group"] == g], spec["draws"])
        for g in ("both", "one_drop", "two_drops")
    }
    _save(
        output / "results.json",
        {
            "protocol": protocol,
            "calibration": calibration,
            "summary": summary,
            "rows": rows,
            "workers": workers,
            "last_session_seconds": perf_counter() - start,
        },
    )
    _save(output / "report-kind.json", {"kind": spec["protocol"]})
    for key, v in summary["both"]["paired"].items():
        print(key, v["energy_mm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/edge-confirmation.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/edge-confirmation"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    run(args.config, args.output, args.workers, args.fit_only)
