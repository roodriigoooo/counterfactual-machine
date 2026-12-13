"""Test whether measured receiver motion should be transferred after noise filtering."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .factor_repairs import _write
from .paired_response import observed_peaks, peaks
from .receiver_sensor import filter_peaks, noise_radius
from .repair_calibration import _stratified_draws
from .response_bank import _digest, _scene, protocol
from .response_study import _load, _predict, _score, _summary, calibrate, summarize
from .world_scenarios import observe_world_drop


def _filtered(inputs, cfg):
    return {
        **inputs,
        "measured": filter_peaks(
            inputs["measured"], cfg["observation_frames"], cfg["inference"]["sigma"], cfg["null_family_alpha"]
        ),
    }


def _predictions(commands, inputs, cfg):
    """Re-use every simulation. Both adjustments choose before viewing labels."""
    start = perf_counter()
    predictions = _predict(commands, _filtered(inputs, cfg), cfg)
    ms = 1000 * (perf_counter() - start)
    raw = _predict(commands, inputs, cfg)
    for seed, run in predictions.items():
        run["arms"]["unfiltered"] = raw[seed]["arms"]["projection"]
    return predictions, ms


def _records(source, split, cfg):
    folder = source / split
    candidates = json.loads((folder / "screen.json").read_text())
    rows = []
    for entry in candidates:
        if max(entry["initial_m"]) >= cfg["goal_m"]:
            continue
        pid, n = entry["parent"], entry["n"]
        info = json.loads((folder / f"{pid}.json").read_text())
        if (info["parent"], info["n"]) != (pid, n):
            raise ValueError("Mismatched saved parent")
        inputs = _load(folder, info, "inputs")
        runs, elapsed = _predictions(info["commands"], inputs, cfg)
        truth = _load(folder, info, "labels")
        np.testing.assert_allclose(truth["initial_m"], entry["initial_m"], atol=1e-11, rtol=0)
        record = _score(info, runs, truth, cfg["goal_m"])
        record.update(
            decoder_ms=elapsed,
            offsets=info["offsets"],
            probe_actions=info["probe_actions"],
            inputs_sha256=info["inputs_sha256"],
            labels_sha256=info["labels_sha256"],
            raw_peaks_m=inputs["measured"].tolist(),
            estimated_peaks_m=_filtered(inputs, cfg)["measured"].tolist(),
        )
        rows.append(record)
    if len({r["parent"] for r in rows}) != len(rows) or any(
        sum(r["n"] == n for r in rows) != cfg["failures_per_size"] for n in cfg["sizes"]
    ):
        raise ValueError("Wrong number of eligible parents")
    return rows


def _score_changes(rows, cfg):
    def values(name):
        return np.array(
            [[np.mean(trial["arms"][name]["crps_mm"]) for trial in r["runs"].values()] for r in rows]
        )

    scores = {key: values(key) for key in ("unfiltered", "projection", "direct")}
    draws = _stratified_draws(rows, cfg["bootstrap_draws"])
    return {
        a + "-" + b: _summary((scores[a] - scores[b]).mean(1), draws)
        for a, b in (("projection", "unfiltered"), ("unfiltered", "direct"), ("projection", "direct"))
    }


def _sensor_audit(rows, cfg):
    """Only after all commands have been chosen, recover true receiver excursions."""
    settings = cfg["inference"]
    raw, filtered, truth = [], [], []
    for row in rows:
        pid = row["parent"]
        world, probes, _, hidden = _scene(pid, row["n"], settings)
        drop = observe_world_drop(world, hidden, probes[0], pid + 1100000, settings["sigma"])
        if len(drop["obs_xy"]) != cfg["observation_frames"]:
            raise ValueError("The cutoff does not apply to this observation duration")
        np.testing.assert_allclose(
            observed_peaks(world, drop["obs_xy"]), row["raw_peaks_m"], rtol=0, atol=1e-12
        )
        values = peaks(drop["clean_xy"])
        np.testing.assert_allclose(values.mean(), row["initial_m"][0], rtol=0, atol=1e-12)
        row["actual_peaks_m"] = values.tolist()
        raw.extend(row["raw_peaks_m"])
        filtered.extend(row["estimated_peaks_m"])
        truth.extend(values)
    x, xhat, y = np.asarray(raw), np.asarray(filtered), np.asarray(truth)
    still = y <= cfg["unchanged_m"]
    small = (xhat == 0) & ~still
    return {
        "receivers": len(y),
        "still": int(still.sum()),
        "still_called_moving": int((still & (xhat > 0)).sum()),
        "small_omitted": int(small.sum()),
        "largest_omitted_mm": float(1000 * y[small].max(initial=0)),
        "median_stationary_mm": float(1000 * np.median(x[still])) if still.any() else None,
        "raw_bias_mm": float(1000 * (x - y).mean()),
        "filtered_bias_mm": float(1000 * (xhat - y).mean()),
        "raw_mae_mm": float(1000 * abs(x - y).mean()),
        "filtered_mae_mm": float(1000 * abs(xhat - y).mean()),
        "cutoff_mm": {
            str(n): 1000
            * noise_radius(n - 1, cfg["observation_frames"], settings["sigma"], cfg["null_family_alpha"])
            for n in cfg["sizes"]
        },
    }


def run(config, output, stage, source):
    cfg = protocol(config)
    # The development replay is a separate diagnosis. Its data are never
    # appended to the confirmatory calibration or evaluation samples.
    root = source if stage == "diagnose" else output
    manifest = root / "protocol.json"
    saved = json.loads(manifest.read_text())
    if stage == "diagnose":
        omitted = (
            "protocol",
            "calibration_start",
            "evaluation_start",
            "observation_frames",
            "null_family_alpha",
        )
        if any(saved.get(k) != v for k, v in cfg.items() if k not in omitted):
            raise ValueError("Different bank settings")
    elif saved != cfg:
        raise ValueError("Changed bank protocol")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output)
    frozen = {
        "protocol_sha256": _digest(manifest),
        "scoring_sha256": {
            name: _digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "sensor_study",
                "receiver_sensor",
                "response_study",
                "repair_calibration",
                "edit_manifold",
            )
        },
    }
    scores = output / "calibration-scores.json"
    bounds = output / "bounds.json"
    if stage == "calibrate":
        if bounds.exists() or (output / "evaluation").exists():
            raise FileExistsError("Calibration must be frozen before evaluation and cannot be overwritten")
        rows = _records(root, "calibration", cfg)
        _write(scores, rows)
        values = calibrate(rows, cfg)
        _write(bounds, {**frozen, "scores_sha256": _digest(scores), "bounds": values})
        print(f"Locked {len(values)} cutoffs from {len(rows)} eligible parents")
        return
    if stage == "evaluate":
        lock = json.loads(bounds.read_text())
        if any(lock[k] != v for k, v in frozen.items()) or _digest(scores) != lock["scores_sha256"]:
            raise ValueError("Calibration, code or protocol changed")
    rows = _records(root, "evaluation", cfg)
    sensor = _sensor_audit(rows, cfg)
    changes = _score_changes(rows, cfg)
    result = {"sensor": sensor, "changes": changes, "rows": rows, "stage": stage, **frozen}
    if stage == "diagnose":
        kind = "receiver-bias-v1"
        result.update(
            protocol=saved, settings={k: cfg[k] for k in ("observation_frames", "null_family_alpha")}
        )
    else:
        kind = cfg["protocol"]
        result.update(protocol=cfg, calibration=lock, summary=summarize(rows, cfg, lock["bounds"]))
    _write(output / "results.json", result)
    _write(output / "report-kind.json", {"kind": kind})
    print(sensor, changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/receiver-sensor.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path, default=Path("artifacts/paired-response"))
    parser.add_argument("--stage", choices=("diagnose", "calibrate", "evaluate"), required=True)
    args = parser.parse_args()
    default = "receiver-bias" if args.stage == "diagnose" else "receiver-sensor"
    run(args.config, args.output or Path("artifacts") / default, args.stage, args.source)
