"""Freeze calibration independently from evaluation; one reference check per distinct choice."""

import json
from pathlib import Path

import numpy as np
import pytest

from counterfactual import rank_confirmation as study
from counterfactual.response_bank import _screen


def test_threshold_is_kth_failure_not_kth_score():
    cfg = {"sizes": [4], "seeds": [0], "failures_per_size": 4, "goal_m": 0.18}
    rows = [
        {
            "n": 4,
            "runs": {"0": {"arms": {"conditional": {"winner": 1, "z": z}}}},
            "worst_m": [0.2, y],
        }
        for z, y in [(1.9, 0.18), (0.8, 0.1), (0.6, 0.05), (0.5, 0)]
    ]
    bounds = {"4/0/conditional": {"q": 1.2}}
    assert study.thresholds(rows, cfg, bounds, 0.4)["4/0"] == {"original": 1.2, "budget": 0.6, "rank": 2}
    with pytest.raises(ValueError, match="nested"):
        study.thresholds(rows, cfg, {"4/0/conditional": {"q": 0.6}}, 0.4)


def test_paired_search_handles_both_cutoff_ties_and_shares_verification(monkeypatch, tmp_path):
    policy = json.loads((Path(__file__).parents[1] / "configs/rank-policy.json").read_text())
    cfg = {
        "policy": policy,
        "seeds": [0, 1, 2],
        "cutoffs": {f"4/{s}": {"budget": 0.5, "original": 1.0} for s in range(3)},
        "bootstrap_draws": 10,
        **{k: policy[k] for k in ("goal_m", "reference_hz", "inference")},
    }
    case = _screen((710001, 4, cfg))
    calls = []
    monkeypatch.setattr(study, "choose_probe", lambda world, probes, *a: probes[1])
    monkeypatch.setattr(study, "prepare", lambda world, menu, *a, seed: (menu, seed))

    def decide(world, data, settings):
        menu, seed = data
        assert settings["cutoffs"]["4"] == 0.5
        calls.append(seed)
        return menu[:2], {
            "selection": 0,
            "score": [0.5, 0.7, 1.0][seed],
            "forecast_calls": 5,
            "full_forecast_calls": 10,
            "observed_calls": 48,
            "ess": 8,
            "omitted_mass": 0,
        }

    def simulate(world, hz):
        calls.append(hz)
        xy = np.zeros((2, 4, 2))
        xy[1, 1:, 0] = 0.17 if len(calls) == 7 else 0.2
        return xy, []

    monkeypatch.setattr(study, "decide", decide)
    monkeypatch.setattr(study, "simulate_pymunk", simulate)
    study.check((case, cfg, tmp_path))
    assert calls == [0, 1, 2, 1920, 1920, 3840, 3840]
    row = json.loads((tmp_path / "710001.json").read_text())
    assert [s["budget"] for s in row["runs"]] == [False, True, True]
    assert [s["original"] for s in row["runs"]] == [False, False, True]
    stats = study.summarize([row], cfg)
    assert stats["arms"]["budget"]["per_seed"] == [[0, 0, 0], [1, 1, 0], [1, 1, 0]]
    assert stats["false_pp"]["mean"] == pytest.approx(100 / 3)
