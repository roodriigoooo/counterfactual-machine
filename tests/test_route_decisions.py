"""Condition on a noisy flag and share only identical simulations."""

import numpy as np
import pytest

from counterfactual import route_bank
from counterfactual.factor_inference import Evidence, infer_factors
from counterfactual.launch_opportunity import identify
from counterfactual.predictive_weights import weight_basis
from counterfactual.route_decisions import predict
from counterfactual.route_screen import verify_screen
from counterfactual.structural_repairs import make_layout
from counterfactual.world_scenarios import DEFAULT_PRIOR, observe_world_drop, sample_world_params

INF = {
    "prior": {**DEFAULT_PRIOR, "striker_mass": None},
    "particles": 5,
    "keep": 2,
    "sigma": 0.004,
    "temperature": 0.155,
}


def _example():
    pid = 640003
    world, probes, commands = make_layout(pid, 4)
    hidden = sample_world_params(np.random.default_rng(pid + 777000), 4, INF["prior"])
    e = next(edit for edit in probes if edit.label == "vel_fast_hi")
    history = [
        (a, observe_world_drop(world, hidden, a, pid + delta)["obs_xy"])
        for a, delta in ((probes[0], 1100000), (e, 3900000))
    ]
    return world, history, commands


def test_mask_uses_later_frontier_and_skips_only_the_striker():
    world, history, _ = _example()
    windows, grid, stops = route_bank.packets(world, history, {"inference": INF})
    assert windows[1].earlier
    assert len(windows[1].candidate.xy) < stops[1]
    assert stops == grid.stops
    assert stops[1] == len(identify(world, *history[1], INF["sigma"]).baseline.xy)
    obs = np.stack([xy for _, xy in history])
    paths = np.stack([obs, obs])
    paths[0, 1, : stops[1], 0, 0] += 10
    scores = weight_basis(paths, obs, stops, [0.155])[:, 1]
    np.testing.assert_allclose(scores, [0.5, 0.5])
    paths[1, 1, : stops[1], 1, 0] += 10
    assert weight_basis(paths, obs, stops, [0.155])[0, 1] > 0.99


def test_exact_reuse_restores_grid_order_and_does_not_merge_nearby_draws(monkeypatch):
    world, history, commands = _example()
    cfg = {"inference": INF, "unchanged_m": 1e-8}
    _, grid, stops = route_bank.packets(world, history, cfg)
    draws = route_bank.sample(world, grid, INF, 42)
    prior, _, _ = infer_factors(
        world, history, Evidence(grid, {}), None, {**INF, "keep": INF["particles"]}, 42, correct=False
    )
    np.testing.assert_array_equal(draws, prior)
    calls = []

    def rollout(world, menu, theta):
        calls.append(len(theta))
        path = np.zeros((len(theta), len(menu), 121, world.n_bodies, 2))
        path[:, :, 1:, 1, 0] = theta[:, None, None, 0]
        return path

    monkeypatch.setattr(route_bank, "_roll", rollout)
    laws = dict.fromkeys(route_bank.ARM, grid)
    stats, values = route_bank._joint_draw(world, history, commands[:3], laws, stops, cfg, 42)
    assert calls == [5, 2] and stats["observed_calls"] == 10 and stats["forecast_calls"] == 6
    for v in values.values():
        np.testing.assert_equal(v[0], v[-1])
    changed = draws.copy()
    changed[3, 0] = np.nextafter(draws[3, 0], np.inf)
    laws["hard"] = None
    monkeypatch.setattr(route_bank, "sample", lambda w, law, inf, seed: changed if law is None else draws)
    route_bank._joint_draw(world, history, commands[:3], laws, stops, cfg, 42)
    assert calls[-2] == 6


def test_screen_denominators_and_first_eligible_stopping_rule():
    cfg = {"sizes": [4], "goal_m": 0.18, "calibration_start": 8, "calibration_per_size": 1, "screen_limit": 3}
    rows = [
        {"parent": 8, "n": 4, "eligible": False, "initial_m": [0.44], "flagged": False},
        {
            "parent": 9,
            "n": 4,
            "eligible": True,
            "initial_m": [0.1, 0.14],
            "flags": [False, False],
            "flagged": False,
        },
        {
            "parent": 10,
            "n": 4,
            "eligible": True,
            "initial_m": [0.05, 0.1],
            "flags": [True, False],
            "flagged": True,
        },
    ]
    verify_screen(rows, cfg, "calibration")
    with pytest.raises(ValueError):
        verify_screen(rows[1:], cfg, "calibration")
    rows[2]["initial_m"] = [0, 0.2]
    with pytest.raises(ValueError):
        verify_screen(rows, cfg, "calibration")


def test_route_arm_and_seed_order_with_known_command_success():
    cfg = {
        "observation_frames": 121,
        "inference": INF,
        "null_family_alpha": 0.05,
        "seeds": [0, 1],
        "goal_m": 0.18,
        "spread_floor_m": 0.008,
        "shrink_m": 0.008,
        "drift_m": 0.08,
    }
    commands = [{"label": k, "cost": 1, "span": [i, i + 1]} for i, k in enumerate(["a", "b"])]
    x = np.zeros((2, 4, 2, 3))
    y = np.zeros((2, 4, 2, 2, 3))
    for j in range(2):
        for i in range(4):
            y[j, i, :, (i + j) % 2, :] = 0.4
    inputs = {
        "original": x,
        "edited": y,
        "weights": np.full((2, 4, 2), 0.5),
        "measured": np.zeros(3),
        "unchanged": y == 0,
    }
    coef = np.zeros((8, 8))
    coef[0] = 0.125
    runs = predict(commands, inputs, cfg, coef)
    for j in range(2):
        for i, k in enumerate(route_bank.ARM):
            for prefix in ("", "direct_", "rank_"):
                assert runs[str(j)]["arms"][prefix + k]["winner"] == (i + j) % 2
