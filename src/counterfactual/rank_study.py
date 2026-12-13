"""Train a small response decoder on past paired simulations, then test on new parents."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .factor_repairs import _write
from .receiver_sensor import filter_peaks
from .repair_calibration import _stratified_draws
from .response_bank import _digest, protocol
from .response_ranks import FEATURES, FIXED, encode, fit
from .response_study import _arm_stats, _load, _score, _subset, _summary, calibrate

LEARNED = ("conditional", "constant", "one_rate")


def _freeze(cfg):
    names = (
        "response_ranks",
        "rank_study",
        "response_study",
        "receiver_sensor",
        "repair_calibration",
        "edit_manifold",
    )
    return {
        "bank": cfg,
        "scoring_sha256": {name: _digest(Path(__file__).with_name(name + ".py")) for name in names},
    }


def _records(root, cfg, split):
    """Keep labels inaccessible to the predictor, even on the calibration split."""
    folder = root / split
    screen = json.loads((folder / "screen.json").read_text())
    for i, n in enumerate(cfg["sizes"]):
        subset = [r for r in screen if r["n"] == n]
        first = cfg[split + "_start"] + i * cfg["screen_limit"]
        if [r["parent"] for r in subset] != list(range(first, first + len(subset))):
            raise ValueError("Screen must contain consecutive parent IDs")
        cases = [r for r in subset if max(r["initial_m"]) < cfg["goal_m"]]
        if (
            len(cases) != cfg["failures_per_size"]
            or len(subset) > cfg["screen_limit"]
            or cases[-1] != subset[-1]
        ):
            raise ValueError("Unexpected eligible parent cohort")
        for case in cases:
            pid = case["parent"]
            info = json.loads((folder / f"{pid}.json").read_text())
            if (info["parent"], info["n"]) != (pid, n):
                raise ValueError("Mismatched parent record")
            yield case, info, _load(folder, info, "inputs")


def _labels(root, split, case, info):
    truth = _load(root / split, info, "labels")
    np.testing.assert_allclose(truth["initial_m"], case["initial_m"], atol=1e-11, rtol=0)
    return truth


def _encode(commands, inputs, cfg, j):
    measured = filter_peaks(
        inputs["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
    )
    return encode(
        commands,
        inputs["weights"][j],
        inputs["original"][j],
        inputs["edited"][j],
        measured,
        inputs["unchanged"][j],
        shrink_m=cfg["shrink_m"],
        drift_m=cfg["drift_m"],
    )


def _training_bank(root, cfg, occupied):
    source = json.loads((root / "protocol.json").read_text())
    keys = (
        "inference",
        "reference_hz",
        "goal_m",
        "seeds",
        "sizes",
        "unchanged_m",
        "shrink_m",
        "tolerance",
        "source_sha256",
    )
    if any(cfg[key] != source[key] for key in keys):
        raise ValueError("Training banks must share the same physical and simulation settings")
    record = {
        "protocol_sha256": _digest(root / "protocol.json"),
        "results_sha256": _digest(root / "results.json"),
    }
    sums, total = 0, 0
    for split in ("calibration", "evaluation"):
        checksum = hashlib.sha256()
        parents = []
        for case, info, inputs in _records(root, source, split):
            pid = case["parent"]
            if pid in occupied:
                raise ValueError("Training and test parents must be disjoint")
            occupied.add(pid)
            parents.append(pid)
            truth = _labels(root, split, case, info)["truth_m"]
            checksum.update(json.dumps(info, sort_keys=True).encode())
            spans = [c["span"] for c in info["commands"]]
            target = np.array([truth[:, a:b].min() for a, b in spans])
            single = np.array([truth[0, a:b].min() for a, b in spans])
            for j in range(len(cfg["seeds"])):
                rep = _encode(info["commands"], inputs, cfg, j)
                sums = sums + np.stack([rep.gram(target), rep.gram(single)])
        record[split] = {"parents": parents, "records_sha256": checksum.hexdigest()}
        total += len(parents)
    record["path"] = str(root)
    return sums / len(cfg["seeds"]), total, record


def train(cfg):
    """Two 64 by 64 sufficient statistics, averaged over parents and seeds."""
    start = perf_counter()
    limit = cfg["screen_limit"] * len(cfg["sizes"])
    occupied = {cfg[split + "_start"] + i for split in ("calibration", "evaluation") for i in range(limit)}
    sums, parents, provenance = 0, 0, []
    for path in cfg["training_sources"]:
        matrix, n, source = _training_bank(Path(path), cfg, occupied)
        provenance.append(source)
        sums = sums + matrix
        parents += n
    if not parents or cfg["reference_hz"] != [1920, 3840]:
        raise ValueError("Need two-rate training banks")
    robust, first = sums / parents
    models = {
        "conditional": fit(robust, cfg["ridge_mm"]),
        "constant": fit(robust, cfg["ridge_mm"], contextual=False),
        "one_rate": fit(first, cfg["ridge_mm"]),
    }
    return {
        **_freeze(cfg),
        "parents": parents,
        "models": models,
        "sources": provenance,
        "features": FEATURES,
        "gram_mm": {"robust": robust.tolist(), "one_rate": first.tolist()},
        "fit_seconds": perf_counter() - start,
    }


def choose(commands, law, goal, floor):
    """Make exactly one blind ranking before any lower-bound calibration."""
    mean, sd = law.moments(floor)
    z = (mean - goal) / sd
    winner = min(range(len(commands)), key=lambda i: (-z[i], commands[i]["cost"], commands[i]["label"]))
    return {
        "winner": winner,
        "z": float(z[winner]),
        "mu_m": mean.tolist(),
        "sd_m": sd.tolist(),
        "pass_probability": law.survival(goal).tolist(),
        "distribution": law,
    }


def predict(commands, inputs, cfg, models):
    """Compute command distributions using only the predictive bank and noisy peaks."""
    runs, ms = {}, []
    matrices = {method: np.asarray(m["coefficient"]) for method, m in models.items()}
    for j, seed in enumerate(cfg["seeds"]):
        start = perf_counter()
        rep = _encode(commands, inputs, cfg, j)
        forecast = rep.predict(matrices["conditional"])
        ms.append((perf_counter() - start) * 1000)
        laws = rep.controls()
        laws["conditional"] = forecast
        for name in ("constant", "one_rate"):
            laws[name] = rep.predict(matrices[name])
        runs[str(seed)] = {
            "arms": {
                k: choose(commands, law, cfg["goal_m"], cfg["spread_floor_m"]) for k, law in laws.items()
            },
            "context": rep.context[:, 1:].tolist(),
            "ranks": (rep.context @ matrices["conditional"]).tolist(),
            "encoding_ms": ms[-1],
        }
    return runs


def _score_blind(info, runs, target, cfg):
    spans = [c["span"] for c in info["commands"]]
    t = np.array([target["truth_m"][:, a:b].min(1) for a, b in spans])
    for run in runs.values():
        for arm in run["arms"].values():
            arm["first_crps_mm"] = (arm["distribution"].crps(t[:, 0]) * 1000).tolist()
    row = _score(info, runs, target, cfg["goal_m"])
    row.update(
        first_m=t[:, 0].tolist(),
        second_m=t[:, 1].tolist(),
        inputs_sha256=info["inputs_sha256"],
        labels_sha256=info["labels_sha256"],
    )
    return row


def read(root, split, cfg, models):
    rows = []
    for case, info, inputs in _records(root, cfg, split):
        runs = predict(info["commands"], inputs, cfg, models)
        target = _labels(root, split, case, info)
        rows.append(_score_blind(info, runs, target, cfg))
    return rows


def summarize(rows, cfg, bounds):
    """All resamples keep the current three seeds inside the same parent."""
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    arms, losses, status, scores = {}, {}, {}, {}
    unchanged = [np.asarray(row["unchanged"]) for row in rows]
    y = [np.asarray(row["worst_m"]) >= cfg["goal_m"] for row in rows]
    for name in (*FIXED, *LEARNED):
        arm, scores[name], status[name], losses[name] = _arm_stats(rows, cfg, bounds, name, indices)
        first, brier = [], []
        for r, label in zip(rows, y, strict=True):
            forecasts = [run["arms"][name] for run in r["runs"].values()]
            first.append(np.mean([a["first_crps_mm"] for a in forecasts]))
            brier.append(np.mean([np.square(np.array(a["pass_probability"]) - label) for a in forecasts]))
        arm["first_crps_mm"] = _summary(np.asarray(first), indices)
        arm["brier"] = _summary(np.asarray(brier), indices)
        arms[name] = arm
    changes = {}
    for a, b in [
        *(("conditional", name) for name in (*FIXED, "constant", "one_rate")),
        ("constant", "projection"),
        ("projection", "direct"),
    ]:
        delta = [x - z for x, z in zip(losses[a], losses[b], strict=True)]
        changes[f"{a}-{b}"] = {
            "crps_mm": _summary(scores[a] - scores[b], indices),
            "changed_mm": _subset(delta, [~m for m in unchanged], indices),
            "unchanged_mm": _subset(delta, unchanged, indices),
            "robust_yield_pp": _summary(100 * (status[a] - status[b])[:, :, 2].mean(1), indices),
            "proposal_rate_pp": _summary(100 * (status[a] - status[b])[:, :, 0].mean(1), indices),
        }
    primary = changes[cfg["primary"]]

    def improves(name):
        return changes[f"conditional-{name}"]["crps_mm"]["ci95"][1] < 0

    forecast = primary["crps_mm"]["ci95"][1] < 0
    controls = forecast and all(improves(n) for n in FIXED)
    a, b = (arms[name]["decisions"]["risk"] for name in cfg["primary"].split("-"))
    ms = [s["encoding_ms"] for row in rows for s in row["runs"].values()]
    return {
        "parents": len(rows),
        "commands": sum(len(r["labels"]) for r in rows),
        "solvable": sum(r["solvable"] for r in rows),
        "arms": arms,
        "paired": changes,
        "forecast_gate": forecast,
        "fixed_gate": controls,
        "context_gate": controls and improves("constant"),
        "decision_gate": primary["robust_yield_pp"]["ci95"][0] > 0 and None not in (a, b) and a <= b,
        "decode_median_p95_ms": np.quantile(ms, [0.5, 0.95]).tolist(),
    }


def run(config, root, stage):
    cfg = protocol(config)
    manifest = root / "protocol.json"
    if cfg != json.loads(manifest.read_text()):
        raise ValueError("Changed bank settings")
    trained = root / "training.json"
    scores, bounds = root / "calibration-scores.json", root / "bounds.json"
    if (root / "results.json").exists():
        raise FileExistsError(root)
    if stage == "fit":
        if trained.exists() or bounds.exists() or (root / "evaluation").exists():
            raise FileExistsError("Do not refit after calibration")
        model = train(cfg)
        _write(trained, model)
        print(model["parents"], {k: m["fit_mm"] for k, m in model["models"].items()}, flush=True)
        return
    model = json.loads(trained.read_text())
    if any(model[k] != v for k, v in _freeze(cfg).items()):
        raise ValueError("Model settings or source changed")
    frozen = {"training_sha256": _digest(trained), "protocol_sha256": _digest(manifest)}
    if stage == "calibrate":
        if bounds.exists() or (root / "evaluation").exists():
            raise FileExistsError("Calibrate once before evaluation")
        rows = read(root, "calibration", cfg, model["models"])
        _write(scores, rows)
        lock = {**frozen, "scores_sha256": _digest(scores), "bounds": calibrate(rows, cfg)}
        _write(bounds, lock)
        print(f"Locked {len(lock['bounds'])} cutoffs from {len(rows)} eligible parents", flush=True)
        return
    lock = json.loads(bounds.read_text())
    if any(lock[k] != v for k, v in frozen.items()) or lock["scores_sha256"] != _digest(scores):
        raise ValueError("Changed training or calibration")
    rows = read(root, "evaluation", cfg, model["models"])
    stats = summarize(rows, cfg, lock["bounds"])
    result = {
        "protocol": cfg,
        "models": model["models"],
        "training_parents": model["parents"],
        "calibration": lock,
        "summary": stats,
        "rows": rows,
    }
    _write(root / "results.json", result)
    _write(root / "report-kind.json", {"kind": cfg["protocol"]})
    print({k: v for k, v in stats.items() if k.endswith("gate")}, stats["paired"][cfg["primary"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/response-ranks.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--stage", choices=("fit", "calibrate", "evaluate"), required=True)
    args = parser.parse_args()
    run(args.config, args.output, args.stage)
