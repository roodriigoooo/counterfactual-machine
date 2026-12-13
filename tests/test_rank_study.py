"""End-to-end training and split hygiene on small local banks."""

import json
from pathlib import Path

import numpy as np
import pytest

from counterfactual.rank_budget import run as run_budget
from counterfactual.rank_confirmation import protocol as confirmation_protocol
from counterfactual.rank_limits import run as run_limits
from counterfactual.rank_policy import export
from counterfactual.rank_study import predict, run
from counterfactual.response_bank import _digest, protocol


def _config(folder, start):
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/response-ranks.json").read_text())
    cfg.update(
        policy=str(root / cfg["policy"]),
        calibration_start=start,
        evaluation_start=start + 100,
        training_sources=[str(folder.parent / "old")],
        sizes=[4],
        seeds=[0, 1],
        failures_per_size=12,
        equal_quota_per_size=2,
        screen_limit=20,
        bootstrap_draws=80,
    )
    folder.mkdir(exist_ok=True)
    path = folder / "settings.json"
    path.write_text(json.dumps(cfg))
    settings = protocol(path)
    (folder / "protocol.json").write_text(json.dumps(settings))
    return path, settings


def _bank(folder, cfg, split):
    root = folder / split
    for dest in ("inputs", "labels"):
        (root / dest).mkdir(parents=True)
    screen = []
    start = cfg[split + "_start"]
    for pid in range(start, start + cfg["failures_per_size"]):
        screen.append({"parent": pid, "n": 4, "initial_m": [0, 0]})
        rng = np.random.default_rng(pid)
        x = np.zeros((2, 8, 3))
        y = rng.uniform(0, 0.7, (2, 8, 6, 3))
        y[:, :, :3] = 0
        commands = [{"label": str(j), "cost": j + 1, "span": [j * 3, (j + 1) * 3]} for j in range(2)]
        info = {"parent": pid, "n": 4, "commands": commands, "probe": "probe"}
        np.savez(
            root / "inputs" / f"{pid}.npz",
            weights=np.full((2, 8), 0.125),
            original=x,
            edited=y,
            measured=np.zeros(3),
            unchanged=y == 0,
        )
        truth = np.zeros((2, 6))
        if pid % 2:
            truth[:, 3:] = 0.22
        np.savez(
            root / "labels" / f"{pid}.npz",
            truth_m=truth,
            initial_m=np.zeros(2),
            unchanged=truth == 0,
        )
        for name in ("inputs", "labels"):
            info[name + "_sha256"] = _digest(root / name / f"{pid}.npz")
        (root / f"{pid}.json").write_text(json.dumps(info))
    (root / "screen.json").write_text(json.dumps(screen))


def test_training_through_blind_evaluation_and_lock(tmp_path):
    source, output = tmp_path / "old", tmp_path / "new"
    _, base = _config(source, 100)
    for split in ("calibration", "evaluation"):
        _bank(source, base, split)
    (source / "results.json").write_text("{}")
    path, _ = _config(output, 100)
    with pytest.raises(ValueError, match="disjoint"):
        run(path, output, "fit")
    path, cfg = _config(output, 300)
    run(path, output, "fit")
    _bank(output, cfg, "calibration")
    run(path, output, "calibrate")
    policy = export(output)
    assert set(policy["cutoffs"]) == {"4"}
    assert np.shape(policy["coefficient"]) == (8, 8)
    _bank(output, cfg, "evaluation")
    with pytest.raises(FileExistsError):
        run(path, output, "calibrate")
    first = output / "evaluation/400.json"
    commands = json.loads(first.read_text())["commands"]
    models = json.loads((output / "training.json").read_text())["models"]
    with np.load(first.parent / "inputs/400.npz") as d:
        forecasts = predict(commands, dict(d), cfg, models)
    locked = output / "calibration-scores.json"
    initial = locked.read_bytes()
    locked.write_bytes(initial + b" ")
    with pytest.raises(ValueError, match="Changed training or calibration"):
        run(path, output, "evaluate")
    with pytest.raises(ValueError, match="matched calibration"):
        export(output)
    locked.write_bytes(initial)
    run(path, output, "evaluate")
    result = json.loads((output / "results.json").read_text())
    assert result["training_parents"] == 24
    assert result["summary"]["parents"] == 12
    assert result["summary"]["solvable"] == 6
    assert len(result["summary"]["arms"]) == 12
    for seed, predictions in forecasts.items():
        for name, decision in predictions["arms"].items():
            assert decision["winner"] == result["rows"][0]["runs"][seed]["arms"][name]["winner"]
    with pytest.raises(FileExistsError):
        run(path, output, "evaluate")
    dest = tmp_path / "limits"
    run_limits(output, dest, "evaluation")
    stats = json.loads((dest / "results.json").read_text())["summary"]
    fit = result["summary"]["arms"]["conditional"]
    assert stats["crps_mm"]["fitted"]["all"]["mean"] == pytest.approx(fit["crps_mm"]["mean"])
    assert stats["counts"]["selected"]["parents"]["mean"] == pytest.approx(fit["decisions"]["robust"])
    assert stats["max_gap_mm"] <= 1e-5
    with pytest.raises(FileExistsError):
        run_limits(output, dest, "evaluation")

    budget = tmp_path / "budget"
    run_budget(output, budget)
    summary = json.loads((budget / "results.json").read_text())["summary"]
    assert summary["original"]["per_seed"] == fit["decisions"]["per_seed"]
    assert summary["budgets"][0]["rank"] == 0
    assert all(arm["proposed"] == 0 for arm in summary["budgets"][0]["arms"].values())
    with pytest.raises(FileExistsError):
        run_budget(output, budget)

    config = tmp_path / "confirm.json"
    settings = {"evaluation_start": 400, "screen_limit": 20, "failures_per_size": 2, "false_budget": 0.16}
    config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="follow"):
        confirmation_protocol(config, output)
    config.write_text(json.dumps({**settings, "evaluation_start": 500}))
    locked = confirmation_protocol(config, output)
    assert locked["reference_hz"] == [1920, 3840]
    assert locked["inference"] == policy["inference"]
