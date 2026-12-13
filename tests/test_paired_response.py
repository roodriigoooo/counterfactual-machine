"""Coupling, saturation, equivariance, decision boundaries and data splits."""

import json
from pathlib import Path

import numpy as np
import pytest

from counterfactual.paired_response import Law, decode, peaks, same_paths, slope
from counterfactual.response_bank import protocol
from counterfactual.response_study import _predict, _score, calibrate, summarize

CONFIG = Path(__file__).resolve().parents[1] / "configs/paired-response.json"


def test_weighted_crps_matches_exact_pair_sum_including_ties():
    rng = np.random.default_rng(37)
    mass = np.array([0.1, 0, 0.3, 0.1, 0.5])
    samples = np.round(rng.random((5, 8)), 1)
    truth = rng.random(8)
    diff = np.abs(samples[:, None, :] - samples[None, :, :])
    expected = mass @ abs(samples - truth) - 0.5 * np.einsum("i,j,ijk->k", mass, mass, diff)
    np.testing.assert_allclose(Law(samples, mass).crps(truth), expected, atol=1e-14)
    np.testing.assert_allclose(Law(samples[:1], np.ones(1)).crps(truth), abs(samples[0] - truth))


def test_projection_preserves_identity_and_detects_broken_coupling():
    w = np.array([0.6, 0.4])
    x = np.array([[0.2, 0.4], [0.8, 0.4]])
    y = np.repeat(x[:, None, :], 4, axis=1)
    measured = np.array([0.35, 0.45])
    result, b = decode(w, x, y, measured, y == x[:, None, :], 0.008)
    np.testing.assert_array_equal(b, np.ones((4, 2)))
    for method in ("projection", "unchanged", "paired"):
        np.testing.assert_allclose(result[method].values, 0.4, atol=1e-14)
    independent = result["product"]
    assert independent.values.shape == (4, 4)
    assert np.all(independent.moments(0)[1] > 0)
    np.testing.assert_allclose(independent.weights, [0.36, 0.24, 0.24, 0.16])
    assert min(independent.values.ravel()) >= 0


def test_regularized_coefficient_minimizes_the_constrained_problem():
    w = np.array([0.2, 0.4, 0.1, 0.3])
    x = np.arange(4).reshape(4, 1) * 0.1
    y = np.stack([0.5 - x, 2 * x, 0.5 * x], axis=1)
    b = slope(x, y, w, 0.008)
    assert b[0, 0] == 0 and b[1, 0] == 1 and 0.5 < b[2, 0] < 0.51

    def cost(beta):
        z = y - beta * x[:, None]
        return w @ ((z[:, :, 0] - w @ z[:, :, 0]) ** 2) + 0.008**2 * (1 - np.asarray(beta).ravel()) ** 2

    for val in np.linspace(0, 1, 200):
        assert np.all(cost(b) <= cost(val) + 1e-14)
    with pytest.raises(ValueError):
        slope(x, y, w, 0)


def test_receiver_and_particle_order_have_no_semantic_effect():
    rng = np.random.default_rng(24)
    x = rng.random((3, 4))
    y = rng.random((3, 5, 4))
    obs = rng.random(4)
    w = np.array([0.2, 0.1, 0.7])
    mask = y < 0.3
    a, _ = decode(w, x, y, obs, mask, 0.008)
    b, _ = decode(w[::-1], x[::-1, ::-1], y[::-1, :, ::-1], obs[::-1], mask[::-1, :, ::-1], 0.008)
    for arm, law in a.items():
        np.testing.assert_allclose(law.crps(0.18), b[arm].crps(0.18))
    with pytest.raises(ValueError):
        decode(w * 2, x, y, obs, mask, 0.008)


def test_unchanged_requires_matching_entire_receiver_motion():
    xy = np.zeros((5, 3, 2))
    xy[3, 2, 0] = 1
    alt = np.repeat(xy[None], 3, axis=0)
    alt[0, :, 0] += 10
    alt[1, 2, 2] += 0.1
    alt[2, 4, 1] += 0.3
    assert np.array_equal(peaks(xy), peaks(alt)[1])
    assert same_paths(xy, alt, 1e-8).tolist() == [[True, True], [True, False], [False, True]]


def test_scores_keep_world_and_corner_pairs_and_never_choose_on_truth():
    commands = [{"cost": 1, "label": "a", "span": [0, 2]}, {"cost": 2, "label": "b", "span": [2, 3]}]
    inputs = {
        "weights": np.array([[0.5, 0.5]]),
        "original": np.zeros((1, 2, 1)),
        "edited": np.array([[[[0.4], [0.1], [0.2]], [[0.1], [0.4], [0.2]]]]),
        "unchanged": np.zeros((1, 2, 3, 1), bool),
        "measured": np.zeros(1),
    }
    cfg = {
        "seeds": [0],
        "spread_floor_m": 0.008,
        "goal_m": 0.18,
        "shrink_m": 0.008,
        "alpha": 0.1,
        "sizes": [4],
        "equal_quota_per_size": 1,
        "primary": "projection-direct",
        "bootstrap_draws": 30,
    }
    info = {"commands": commands, "n": 4, "parent": 1, "probe": "p"}
    target = {
        "truth_m": np.array([[0.5, 0.5, 0.2], [0.5, 0.5, 0.17]]),
        "initial_m": np.zeros(2),
        "unchanged": np.zeros((2, 3, 1), bool),
    }
    rows = []
    for i in range(10):
        predictions = _predict(commands, inputs, cfg)
        raw = predictions["0"]["arms"]["direct"]
        assert raw["winner"] == 1 and raw["mu_m"] == [0.1, 0.2]
        row = _score({**info, "parent": i}, predictions, target, 0.18)
        assert row["solvable"] and row["worst_m"] == [0.5, 0.17]
        rows.append({**row, "decoder_ms": 0})
    bounds = calibrate(rows, cfg)
    assert bounds["4/0/direct"]["q"] == pytest.approx(3.75)
    stats = summarize(rows, cfg, bounds)
    assert not stats["forecast_gate"] and not stats["decision_gate"]
    assert stats["arms"]["direct"]["decisions"]["proposed"] == 0
    assert stats["arms"]["direct"]["unchanged_mm"] is None


def test_protocol_rejects_overlapping_parent_blocks_and_ignores_old_thresholds(tmp_path):
    config = json.loads(CONFIG.read_text())
    config["policy"] = str(CONFIG.with_name("launch-policy.json"))
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(config))
    assert "selected" not in protocol(path)
    config["evaluation_start"] = config["calibration_start"] + 30
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Overlapping"):
        protocol(path)
