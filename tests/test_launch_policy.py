"""Portable calibrated planning must operate without model weights or evaluation caches."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from counterfactual import launch_policy
from counterfactual.launch_policy import propose
from counterfactual.structural_repairs import make_layout

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/launch-policy.json"


@pytest.fixture
def restore_threads():
    previous = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.usefixtures("restore_threads")
def test_portable_live_case_and_cache(tmp_path, monkeypatch):
    output = tmp_path / "case"
    policy = json.loads(CONFIG.read_text())
    result = launch_policy.run(560105, 4, output, CONFIG)
    assert not result["cached"]
    assert result["status"] == "verified" and result["verified_commands"] == 1
    assert result["forecast_calls"] < result["full_forecast_calls"]
    assert result["reference_checks"] == 2 * 5
    assert result["measured_worst_mm"] > result["predicted_lower_mm"] > 180
    assert result["command"]["dx"] == -0.025 and result["command"]["dy"] == 0.02
    record = json.loads((output / "results.json").read_text())
    assert record["policy"] == policy
    assert len(record["observations"]) == 2
    assert record["decision"]["mean_m"].count(None) > 0
    for fmt in ("svg", "png", "pdf"):
        assert (output / ("repair." + fmt)).stat().st_size > 1000
    monkeypatch.setattr(launch_policy, "trial", lambda *args: pytest.fail("Cache must be self-contained"))
    assert launch_policy.run(560105, 4, output, CONFIG)["cached"]
    with pytest.raises(ValueError):
        launch_policy.run(560886, 5, output, CONFIG)


def test_observation_contract_does_not_allow_a_scored_probe_or_unseen_count():
    policy = json.loads(CONFIG.read_text())
    w, probes, candidates = make_layout(560105, 4)
    blank = np.zeros((121, 4, 2))
    with pytest.raises(ValueError, match="probe"):
        propose(w, candidates, [(probes[0], blank), (candidates[0], blank)], policy)
    with pytest.raises(ValueError, match="probe"):
        propose(w, candidates, [(probes[0], blank)], policy)
    w, probes, candidates = make_layout(512005, 2)
    with pytest.raises(ValueError, match="threshold"):
        propose(w, candidates, [], policy)


def test_no_new_data_needed_when_base_already_succeeds(monkeypatch):
    monkeypatch.setattr(
        launch_policy, "choose_probe", lambda *args: pytest.fail("No probe on a passing base")
    )
    record = launch_policy.trial(560000, 4, json.loads(CONFIG.read_text()))
    assert record["status"] == "not_eligible"
    assert record["verifications"] == 0
    assert "decision" not in record
