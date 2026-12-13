"""Check contact and bypass branches against ordinary sensor and physics records."""

import json
from pathlib import Path

import numpy as np
import pytest

from counterfactual.conditional_launch import conditional_launch
from counterfactual.launch_inference import _project
from counterfactual.launch_opportunity import (
    branch_project,
    free_prefix,
    identify,
    resolve,
)
from counterfactual.opportunity_study import _experiment, summarize
from counterfactual.structural_repairs import make_layout
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR,
    observe_world_drop,
    sample_world_params,
)

PRIOR = dict(DEFAULT_PRIOR, striker_mass=None)


def _check(parent, n, index):
    world, probes, _ = make_layout(parent, n)
    hidden = sample_world_params(np.random.default_rng(parent + 777000), n, PRIOR)
    edit = probes[0] if index == 0 else probes[1 + parent % (len(probes) - 1)]
    obs = observe_world_drop(world, hidden, edit, parent + index + 1100000)["obs_xy"]
    return world, hidden, (edit, obs), identify(world, edit, obs, 0.004)


def test_free_flight_is_material_independent_and_does_not_invent_a_jump():
    _, truth, _, candidate = _check(590024, 2, 1)
    assert not candidate.earlier
    f = candidate.window("first")
    g = np.array([truth.gravity_scale])
    d = np.array([truth.air_drag])
    cost, term, hits = branch_project(f, g, d, 1920, 0.004, True)
    assert not hits[0]
    assert term["precision"][0] == 0 and term["cap"][0] == 0
    assert np.isfinite(cost[0])
    assert not np.isfinite(_project(f, g, d, 1920, 0.004)[0][0])
    post, mass = resolve([candidate], PRIOR, 0.004, mode="first", seed=73101)
    assert mass[0] < 0.01
    sample = post.sample(np.random.default_rng(7), 4096)
    np.testing.assert_allclose(sample[:, 2:].mean(0), [0.7, 0.3], atol=0.015)
    assert free_prefix(f).surface is None


def test_weak_bumper_before_major_turn_has_a_separate_window():
    _, hidden, _, choice = _check(590392, 5, 0)
    assert choice.earlier
    assert choice.window("first").surface.id == "bumper_0"
    assert choice.window("turn").surface.id == "ramp_0"
    assert choice.window("censor").surface is None
    assert len(choice.window("censor").xy) < len(choice.candidate.xy) < len(choice.baseline.xy)
    _, term, hits = branch_project(
        choice.candidate, np.array([hidden.gravity_scale]), np.array([hidden.air_drag]), 1920, 0.004, True
    )
    assert hits[0] and term["precision"][0] > 0
    post, mass = resolve([choice], PRIOR, 0.004, mode="first", seed=73101)
    assert mass[0] > 0.95 and not post.fallback
    with pytest.raises(ValueError):
        choice.window("guess")


def test_turn_control_matches_frozen_integration_and_joint_order():
    w, _, obs, a = _check(512005, 2, 0)
    _, _, _, b = _check(512005, 2, 1)
    ref = conditional_launch(w, [obs], PRIOR)
    base, _ = resolve([a], PRIOR, 0.004, mode="turn", seed=73101)
    assert not ref.fallback and not base.fallback
    np.testing.assert_allclose(base.weights, ref.weights)
    np.testing.assert_allclose(base.points, ref.points)
    x, h = resolve([a, b], PRIOR, 0.004, mode="first", seed=73101)
    y, k = resolve([b, a], PRIOR, 0.004, mode="first", seed=73101)
    np.testing.assert_allclose(x.points, y.points)
    np.testing.assert_allclose(x.weights, y.weights)
    np.testing.assert_allclose(h, k[::-1])
    assert np.all((h >= 0) & (h <= 1 + 1e-12))


def test_aggregate_uses_a_parent_once_for_both_observations():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/contact-opportunity.json").read_text())
    cfg.update(inference={"sigma": 0.004, "prior": PRIOR}, bootstrap_draws=50, seeds=[73101])
    rows = [_experiment((pid, n, cfg)) for pid, n in [(590392, 5), (590024, 2)]]
    result = summarize(rows, cfg)
    assert result["parents"] == 2 and result["earlier_windows"] == 2
    assert result["paired"]["first-turn"]["all"]["n"] == 2
    assert result["paired"]["first-turn"]["earlier"]["n"] == 1
    assert result["arms"]["turn"]["exceptions"] == 3
    assert result["arms"]["first"]["exceptions"] == 0
