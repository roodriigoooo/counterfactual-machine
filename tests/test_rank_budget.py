"""Blind event votes and conservative false-proposal ranks."""

from itertools import product

import numpy as np
import pytest

from counterfactual.rank_budget import SCORES, false_ranks, predict


def test_gain_reranks_events_instead_of_masking_sorted_excursions():
    # Both worlds reach exactly the goal. Only one improves at every corner.
    cfg = {
        "goal_m": 0.18,
        "spread_floor_m": 0.008,
        "shrink_m": 0.008,
        "drift_m": 0.08,
        "observation_frames": 121,
        "inference": {"sigma": 0.004},
        "null_family_alpha": 0.05,
    }
    commands = [{"span": [0, 2], "cost": 1, "label": "A"}]
    inputs = {
        "weights": np.array([[0.25, 0.75]]),
        "original": np.array([[[0.18], [0.08]]]),
        "edited": np.array([[[[0.24], [0.18]], [[0.18], [0.18]]]]),
        "measured": np.array([0.12]),
        "unchanged": np.zeros((1, 2, 2, 1), bool),
    }
    coefficient = np.zeros((8, 8))
    coefficient[0, 0] = 1  # Minimum of four independent direct draws.
    for _ in range(2):
        run = predict(commands, inputs, cfg, coefficient, 0)
        assert run["pass"] == 1
        assert run["gain"] == pytest.approx(0.75**4)
        for key in ("weights", "original", "edited", "unchanged"):
            inputs[key] = inputs[key][:, ::-1]


def test_all_leave_one_out_false_proposals_obey_rank_budget_with_ties():
    # Enumerate every assignment of outcomes, not just scores with distinct ranks.
    cfg = {"sizes": [4], "seeds": [0], "failures_per_size": 4}
    for outcomes in product((False, True), repeat=5):
        rows = [
            {"parent": i, "n": 4, "runs": [{"robust": ok, "margin": z, "pass": 1, "gain": 0.5}]}
            for i, (ok, z) in enumerate(zip(outcomes, [1, 3, 3, 4, 4], strict=True))
        ]
        for i, test in enumerate(rows):
            # Only the first test record matters. Fill out the size stratum with
            # distinct parents to check that other evaluation labels are ignored.
            extra = [dict(test, parent=10 + j) for j in range(3)]
            false_ranks(rows[:i] + rows[i + 1 :], [test, *extra], cfg)
            run = test["runs"][0]
            expected = 1 + sum(
                not ok and j != i and r["runs"][0]["margin"] >= run["margin"]
                for j, (ok, r) in enumerate(zip(outcomes, rows, strict=True))
            )
            assert run["false_rank"] == dict.fromkeys(SCORES, expected)
        for limit in range(5):
            false = sum(
                not ok and r["runs"][0]["false_rank"]["margin"] <= limit
                for ok, r in zip(outcomes, rows, strict=True)
            )
            assert false <= limit
    with pytest.raises(ValueError, match="disjoint"):
        false_ranks(rows[:4], rows[1:], cfg)
