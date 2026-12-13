"""The ranked policy uses two observations and verifies only a selected edit."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from counterfactual import rank_policy
from counterfactual.factor_repairs import _commands
from counterfactual.structural_repairs import make_layout

CONFIG = Path(__file__).resolve().parents[1] / "configs/rank-policy.json"


@pytest.fixture
def policy():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield json.loads(CONFIG.read_text())
    finally:
        torch.set_num_threads(previous)


def test_ranked_demo_portable_fresh_and_cached(tmp_path, monkeypatch, policy):
    output = tmp_path / "scene"
    report = rank_policy.run(560105, 4, output, CONFIG)
    assert report["decoder"] == "ranked" and not report["cached"]
    assert report["status"] == "verified" and report["verified_commands"] == 1
    assert report["measured_worst_mm"] > report["predicted_lower_mm"] >= 180
    assert report["command"]["dx"] == -0.025 and report["command"]["dy"] == 0.020
    assert report["reference_checks"] == 10
    assert report["probe_calls"] == report["observed_calls"] == 48
    assert report["forecast_calls"] < report["full_forecast_calls"]
    record = json.loads((output / "results.json").read_text())
    assert len(record["observations"]) == 2
    assert record["policy"] == policy
    selected = record["decision"]
    pairs = selected["queried_pairs"]
    assert len({tuple(p) for p in pairs}) == report["forecast_calls"]
    assert len(set(selected["queried"])) * 8 > len(pairs)
    a, b = selected["commands"][selected["selection"]]["span"]
    assert sum(a <= j < b for j, _ in pairs) == 8 * (b - a)
    assert sum(selected["ranks"]) == pytest.approx(1)
    assert sum(selected["mass"]) == pytest.approx(1)
    assert selected["predicted_worst_m"] == pytest.approx(np.dot(selected["mass"], selected["support_m"]))
    for ext in ("png", "svg", "pdf"):
        assert (output / f"ranked-repair.{ext}").stat().st_size > 1000
    monkeypatch.setattr(rank_policy, "trial", lambda *a: pytest.fail("Cached run must not simulate"))
    assert rank_policy.run(560105, 4, output, CONFIG)["cached"]
    with pytest.raises(ValueError):
        rank_policy.run(560105, 5, output, CONFIG)
    (output / "report-kind.json").write_text('{"kind":"other"}')
    with pytest.raises(FileExistsError):
        rank_policy.run(560105, 4, output, CONFIG)


def test_abstention_never_runs_verification(monkeypatch, policy):
    calls = []
    simulate = rank_policy.simulate_pymunk

    def track(world, hz):
        calls.append(hz)
        return simulate(world, hz)

    monkeypatch.setattr(rank_policy, "simulate_pymunk", track)
    record = rank_policy.trial(560886, 5, policy)
    assert calls == [3840]  # Eligibility only. The original observation supplies the other clock.
    assert record["status"] == "abstained" and record["verifications"] == 0
    assert record["decision"]["selection"] is None
    assert "offsets" not in record
    monkeypatch.setattr(rank_policy, "choose_probe", lambda *a: pytest.fail("Ineligible"))
    assert rank_policy.trial(560000, 4, policy)["status"] == "not_eligible"


def test_rejects_probe_aliases_at_center_and_corners_and_malformed_records(policy, monkeypatch):
    world, probes, candidates = make_layout(560105, 4)
    blank = np.zeros((121, 4, 2))
    original = (probes[0], blank)
    offsets, _ = _commands(world, candidates, policy)
    monkeypatch.setattr(rank_policy, "_fit_worlds", lambda *a: pytest.fail("Should reject before inference"))
    for e in offsets[:2]:
        with pytest.raises(ValueError, match="probe"):
            rank_policy.propose(world, candidates, [original, (replace(e, label="alias"), blank)], policy)
    with pytest.raises(ValueError, match="sensor"):
        rank_policy.propose(world, candidates, [original, (probes[1], blank[:2])], policy)
    with pytest.raises(ValueError, match="probe"):
        rank_policy.propose(world, candidates, [original], policy)
    with pytest.raises(ValueError, match="calibration"):
        rank_policy.propose(make_layout(512005, 2)[0], [], [], policy)
