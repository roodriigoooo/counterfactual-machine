"""Bounds must preserve every winner, including ties at a calibrated threshold."""

import numpy as np
import pytest

from counterfactual.factor_repairs import command_statistics
from counterfactual.lazy_repair import replay_means, score_bound, select_lazy
from counterfactual.repair_calibration import rank_commands, select_commands


def test_current_score_can_rise_while_the_dual_bound_remains_valid():
    w = np.array([0.5, 0.5])
    x = np.array([0.1, 0.9])
    # A new offset cuts only the high draw, reducing dispersion to the floor.
    best = np.array([0.1, 0.10])
    assert x.mean() / x.std() < best.mean() / 0.008
    assert score_bound(x, w, 0.008) >= best.mean() / 0.008
    assert score_bound(x, w, 0.008) < score_bound(x, w, 0.008, dual=False)


def test_positive_dual_bound_dominates_feasible_completions():
    rng = np.random.default_rng(25)
    for _ in range(180):
        count = rng.integers(1, 25)
        weights = rng.dirichlet(np.ones(count))
        x = rng.normal(0.085, 0.15, count)
        floor = rng.uniform(0.005, 0.08)
        bound = score_bound(x, weights, floor)
        y = np.minimum(x, rng.normal(0.15, 0.25, (100, count)))
        mean = y @ weights
        sd = np.sqrt(np.square(y - mean[:, None]) @ weights)
        score = mean / np.maximum(floor, sd)
        assert np.all(score[mean >= 0] <= bound + 1e-10)


def test_lazy_decision_matches_exhaustive_with_unequal_weights_and_supports():
    rng = np.random.default_rng(72)
    for _ in range(125):
        commands, spans = [], []
        last = 0
        for i in range(6):
            end = last + int(rng.choice([1, 5, 9]))
            spans.append((last, end))
            commands.append({"label": str(i), "span": spans[-1], "cost": rng.integers(1, 4)})
            last = end
        w = np.r_[rng.dirichlet(np.ones(7)), 0]
        values = np.exp(rng.normal(-1.1, 0.41, (8, last)))
        full = command_statistics(values, w, spans, 0.008, 0.18)
        rank = rank_commands(commands, full, 0.18)
        t = rng.uniform(0, 2)
        target = select_commands(rank, {"selected": t, "simultaneous": 0})["selected"]
        replay = replay_means(commands, full, 0.18, 0.008, t)
        assert replay.choice == target
        for dual in (True, False):
            asked = []

            def read(j, asked=asked, values=values):
                asked.append(j)
                return values[:, j]

            result = select_lazy(commands, read, w, 0.18, 0.008, t, dual=dual)
            assert result.choice == target
            assert len(set(asked)) == len(asked) <= last
            assert tuple(asked) == result.queried
            if target is not None:
                assert result.score == pytest.approx(rank["joint"][target])


def test_ties_and_zero_weight_particles_do_not_change_selection():
    commands = [
        {"span": (0, 2), "label": "b", "cost": 1},
        {"span": (2, 4), "label": "a", "cost": 1},
        {"span": (4, 6), "label": "c", "cost": 0.5},
    ]

    # The last center fails, so the last corner must never be read.
    def read(i):
        assert i != 5
        return [0.25 if i < 4 else 0.05, 0.0]

    result = select_lazy(commands, read, [1.0, 0.0], 0.125, 0.0625, 2.0)
    assert result.choice == 1 and result.score == 2.0
    assert len(result.queried) == 5
    with pytest.raises(ValueError):
        select_lazy(commands, read, [1, 0], 0.125, 0.0625, -1)
