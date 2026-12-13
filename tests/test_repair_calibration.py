"""Fixed-command selection, marginal calibration and paired evaluation."""

import numpy as np
import pytest

from counterfactual.factor_repairs import command_statistics, regression_adjust
from counterfactual.repair_calibration import (
    calibration_scores,
    evaluate,
    fit_bounds,
    rank_commands,
    select_commands,
)

COMMANDS = [
    {"label": "launch", "span": [0, 2], "cost": 0.5},
    {"label": "shift", "span": [2, 4], "cost": 1.0},
]
CFG = {
    "alpha": 0.1,
    "seeds": [0, 1],
    "sizes": [4],
    "goal_m": 0.18,
    "bootstrap_draws": 200,
    "quota_fractions": [0.5],
    "failures_per_size": 2,
}


def _prediction():
    # The two worlds disagree about which offset of the launch succeeds.
    values = np.array([[0.16, 0.26, 0.19, 0.19], [0.26, 0.16, 0.23, 0.19]])
    stats = command_statistics(values, np.full(2, 0.5), [c["span"] for c in COMMANDS], 0.008, 0.18)
    return {**stats, "forecast_ms": 6, "path_score": 2.1, "median_spread_m": 0.03}


def _row(pid, worst):
    return {
        "parent": pid,
        "n": 4,
        "commands": COMMANDS,
        "initial_m": [0.15, 0.15],
        "probe": "turn",
        "probe_ms": 1,
        "probe_actions": 3,
        "truth_m": [[0.19, 0.11, 0.21, 0.19], [0.19, 0.13, 0.21, worst]],
        "predictions": {str(s): {"edge": _prediction()} for s in CFG["seeds"]},
    }


def test_joint_success_requires_one_world_to_pass_every_offset():
    pred = _prediction()
    np.testing.assert_allclose(pred["point_mean"], [0.21, 0.21, 0.21, 0.19])
    np.testing.assert_allclose(pred["joint_mean"], [0.16, 0.19])
    assert pred["success_mass"] == [0, 1]
    ranking = rank_commands(COMMANDS, pred, CFG["goal_m"])
    assert ranking["nominal"] == 0
    assert ranking["best_joint"] == 1
    choices = select_commands(ranking, {"selected": 2.0, "simultaneous": 1.0})
    assert choices == {"nominal": 0, "joint": 1, "selected": None, "simultaneous": 1}
    # The selected policy cannot switch to a cheaper passing command after calibration.
    assert select_commands(ranking, {"selected": 3.0, "simultaneous": 0.1})["simultaneous"] == 0


def test_truth_never_changes_selection_and_the_worse_reference_rate_counts():
    pred = _prediction()
    ranking = rank_commands(COMMANDS, pred, CFG["goal_m"])
    row = _row(5, 0.15)
    scores = calibration_scores(row, pred, ranking)
    assert scores["selected"] == pytest.approx(5.0)
    assert scores["simultaneous"] == pytest.approx(5.0)
    row["truth_m"][1][1] = -0.10
    changed = calibration_scores(row, pred, ranking)
    assert changed["selected"] == scores["selected"]
    assert changed["simultaneous"] > scores["simultaneous"]
    assert rank_commands(COMMANDS, pred, CFG["goal_m"]) == ranking


def test_calibration_keeps_seeds_separate_and_counts_abstentions_in_yield():
    calibration = [_row(i, 0.19 - i * 0.0002) for i in range(96)]
    bounds = fit_bounds(calibration, CFG)
    for key in ("4/0/edge", "4/1/edge"):
        assert bounds[key]["parents"] == 96
        assert bounds[key]["rank"] == 88
        assert bounds[key]["selected"] == pytest.approx(87 * 0.0002 / 0.008)
    results = evaluate([_row(1000, 0.19), _row(1001, 0.17)], bounds, CFG)
    assert results["parents"] == 2
    assert results["solvable"] == 1
    assert results["coverage"]["edge/selected"] == 0.5
    assert results["path_radius_m"]["edge"] == pytest.approx(0.063)
    assert results["median_ms"]["edge"] == 7
    nominal, joint, selected = (results["decisions"]["edge/" + k] for k in ("nominal", "joint", "selected"))
    assert nominal["center"] == 2 and nominal["robust"] == 0
    assert joint["per_seed"] == [[2, 2, 1], [2, 2, 1]]
    assert joint["risk"] == joint["yield"] == 0.5
    assert selected["risk"] is selected["risk_ci95"] is None
    assert selected["abstained"] == 2 and selected["yield"] == 0


def test_regression_adjustment_shares_one_weighted_fit_across_commands():
    x = np.array([[0.1, 0.3], [0.2, 0.2], [0.3, 0.1]])
    y = np.column_stack([x, 2 * x[:, 0] + 0.1, np.full(3, 0.21)])
    measured = np.array([0.18, 0.22])
    w = np.array([0.2, 0.3, 0.5])
    corrected = regression_adjust(y, x, measured, w, 1e-6)
    np.testing.assert_allclose(corrected, np.tile([0.18, 0.22, 0.46, 0.21], (3, 1)), atol=1e-9)
    # With no predictive variation the adjustment must be exactly zero.
    np.testing.assert_allclose(regression_adjust(y, np.zeros_like(x), measured, w, 0.04), y)
    # Reordering the observed releases must not change the fit.
    np.testing.assert_allclose(
        regression_adjust(y, x[:, ::-1], measured[::-1], w, 0.04),
        regression_adjust(y, x, measured, w, 0.04),
    )
