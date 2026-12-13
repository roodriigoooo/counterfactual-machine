"""Independent probability, physics, symmetry and information-boundary checks."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch

from counterfactual.collision_factors import (
    FEATURES,
    RatioCritic,
    RatioHead,
    contact_windows,
    draw_masses,
    mass_forest,
    momentum_potentials,
    ratio_grid,
)
from counterfactual.launch_inference import _basis, _friction_law, infer_launch
from counterfactual.repair_routes import contact_summary, first_difference, route
from counterfactual.world_engine import (
    Intervention,
    apply_world_params,
    simulate_adaptive,
)
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR,
    generate_cascade_world,
    mirror_world,
    observe_world_drop,
    sample_world_params,
)
from counterfactual.world_smc import tempered_world_log_likelihood

PRIOR = {**DEFAULT_PRIOR, "striker_mass": None}


def test_first_disagreement_keeps_ties_and_mistiming_separate():
    actual = {(0, 2): 93, (2, 3): 120, (1, 2): 120}
    assert route(actual) == ("0-2", "1-2+2-3")
    assert first_difference(route(actual), ("0-2",)) == {"index": 1, "actual": "1-2+2-3", "predicted": None}
    ro = {
        "weights": np.array([0.5, 0.2, 0.3]),
        "pairs_list": [actual, {(0, 2): 140}, {}],
        "paths": np.zeros((3, 1, 5, 4, 2)),
    }
    ro["paths"][0, 0, 1:, 1:, 0] = 0.3
    score = contact_summary(ro, actual, 0.18)
    assert score["same_first"] == pytest.approx(0.7)
    assert score["same_first_late_or_early"] == pytest.approx(0.2)
    assert score["same_order"] == score["success_probability"] == 0.5
    assert score["routes"][0]["travel_mm"] == pytest.approx(300)


@pytest.mark.parametrize("hz", [1920, 3840])
@pytest.mark.parametrize("drag", [0, 1e-10, 1e-4, 0.4])
def test_flight_basis_matches_discrete_integrator(hz, drag):
    ticks = np.arange(hz // 2)
    decay = np.exp(-drag / hz)
    x, v = -0.7, 1.2
    path = []
    for _ in ticks:
        path.append(x)
        x += v / hz
        v = decay * v - 9.81 / hz
    a, b = _basis(ticks, drag, hz)
    np.testing.assert_allclose(-0.7 + 1.2 * a - 9.81 * b, path, rtol=0, atol=2e-10)


def test_sliding_and_sticking_integral_matches_dense_numerical_integration():
    terms = [
        {
            "friction": 0.6,
            "intercept": np.array([2.0]),
            "slope": np.array([1.5]),
            "cap": np.array([limit]),
            "tangent": np.array([measured]),
            "precision": np.array([500.0]),
        }
        for limit, measured in [(0.25, 0.22), (0.55, 0.49)]
    ]
    e = np.array([[0.48, 0.87]])
    laws = _friction_law(terms, e, [0.05, 0.55])
    mu = np.linspace(0.05, 0.55, 50001)[:, None]
    impulse = mu * 0.6 * (2 + 1.5 * e)
    rss = (np.minimum(impulse, 0.25) - 0.22) ** 2 + (np.minimum(impulse, 0.55) - 0.49) ** 2
    integral = np.trapezoid(np.exp(-250 * rss), mu[:, 0], axis=0)
    np.testing.assert_allclose(sum(np.exp(law[0][0]) for law in laws), integral, rtol=1e-7)
    assert laws[-1][1].all()  # All surfaces stick, leaving a uniform friction tail.


def test_launch_posterior_uses_only_noisy_tracks_and_is_drop_invariant():
    world, menu = generate_cascade_world(400015, 2)
    p = sample_world_params(np.random.default_rng(2), 2, PRIOR)
    obs = [(edit, observe_world_drop(world, p, edit, i)["obs_xy"]) for i, edit in enumerate(menu[:2])]
    posterior = infer_launch(world, obs, PRIOR)
    other = infer_launch(world, obs[::-1], PRIOR)
    np.testing.assert_allclose(posterior.points, other.points, atol=1e-10)
    np.testing.assert_allclose(posterior.weights, other.weights, atol=1e-10)
    draws = posterior.sample(np.random.default_rng(0), 4096)
    np.testing.assert_allclose(draws.mean(0)[:2], [p.gravity_scale, p.air_drag], atol=0.045)
    bounds = np.array([PRIOR[k] for k in ("gravity_scale", "air_drag", "restitution", "friction")])
    assert np.all((draws >= bounds[:, 0]) & (draws <= bounds[:, 1]))
    with pytest.raises(ValueError):
        infer_launch(world, [], PRIOR)


def test_no_contact_keeps_unidentified_material_and_mass_at_prior():
    base, menu = generate_cascade_world(400020, 2)
    world = replace(base, bodies=base.bodies[:1], segments=(), bumpers=(), horizon=0.32)
    p = sample_world_params(np.random.default_rng(32), 1, PRIOR)
    xy = observe_world_drop(world, p, menu[0], 100)["obs_xy"]
    posterior = infer_launch(world, [(menu[0], xy)], PRIOR)
    assert posterior.impacts == (None,)
    draws = posterior.sample(np.random.default_rng(19), 10000)
    np.testing.assert_allclose(draws[:, 2:].mean(0), [0.7, 0.3], atol=0.005)
    np.testing.assert_allclose(draws[:, 2:].std(0), 0.5 / np.sqrt(12), atol=0.005)
    uniforms = np.random.default_rng(0).random((24, 4))
    forest = mass_forest(4, {}, PRIOR["mass"])
    m, correction = draw_masses(forest, uniforms, PRIOR["mass"], 6)
    np.testing.assert_allclose(m, 0.45 + 1.75 * uniforms, atol=1e-14)
    np.testing.assert_allclose(correction, 0, atol=1e-14)


def test_density_respects_exchange_reflection_and_missing_drop():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        x = torch.randn(4, 3, 2, FEATURES)
        x[:, -1] = 0
        head = RatioHead(PRIOR["mass"])
        critic = RatioCritic()
        for model in (head, critic):
            torch.testing.assert_close(model(x), model(x.flip(1)))
            torch.testing.assert_close(model(x), model(x[:, :-1]))
            torch.testing.assert_close(model(x.flip(2)), model(x).flip(1))
        torch.testing.assert_close(head(x).sum(1), torch.ones(4))

    world, menu = generate_cascade_world(400000, 2)
    pos = np.zeros((31, 2, 2))
    t = (np.arange(31) - 15) / 60
    pos[:, 0, 0] = 2 * np.minimum(t, 0)
    pos[:, 1, 0] = sum(b.radius for b in world.bodies) + np.maximum(t, 0)
    x = contact_windows(world, [(menu[0], pos)], 0.004)
    reflected = contact_windows(mirror_world(world), [(menu[0], pos * [-1, 1])], 0.004)
    np.testing.assert_allclose(x[0, 1], reflected[0, 1])
    q = momentum_potentials(x, PRIOR["mass"], 0.004)[0, 1]
    edges, _ = ratio_grid(PRIOR["mass"])
    assert abs(edges[np.argmax(q)] - np.log(2)) < 0.18


def test_prior_cdf_and_sum_product_agree_with_full_joint_enumeration():
    bounds = PRIOR["mass"]
    edges, prior = ratio_grid(bounds)
    np.testing.assert_allclose(prior, prior[::-1], atol=1e-14)
    assert prior.sum() == pytest.approx(1)
    # Scaling the two bounds leaves the entire contrast prior unchanged.
    np.testing.assert_allclose(ratio_grid(np.array(bounds) * 3)[1], prior, atol=1e-14)
    q = prior * np.exp(edges[1:])
    q /= q.sum()
    count = 5
    forest = mass_forest(3, {(0, 1): q, (1, 2): q[::-1]}, bounds, count)
    assignments = np.array(list(product(range(count), repeat=3)))
    centers = 0.45 + (assignments + 0.5) * 1.75 / count
    bin_ids = np.searchsorted(edges[1:-1], np.log(centers[:, 1:] / centers[:, :-1]))
    exact = (q / prior)[bin_ids[:, 0]] * (q[::-1] / prior)[bin_ids[:, 1]]
    exact /= exact.sum()
    approx = np.ones(len(exact))
    for node in forest:
        index = 0 if node.parent is None else assignments[:, node.parent]
        approx *= node.probabilities[index, assignments[:, node.disk]]
    np.testing.assert_allclose(approx, exact, atol=1e-14)
    rng = np.random.default_rng(9)
    m, correction = draw_masses(forest, rng.random((120, 3)), bounds, prior_draws=30)
    index = np.floor((m - bounds[0]) * count / (bounds[1] - bounds[0])).astype(int)
    q_draw = exact[np.ravel_multi_index(index.T, (count,) * 3)]
    np.testing.assert_allclose(np.exp(-correction), 0.25 + 0.75 * count**3 * q_draw, atol=1e-12)


def test_prefix_mask_removes_only_striker_data_already_conditioned_on():
    base, _ = generate_cascade_world(400011, 2)
    params = sample_world_params(np.random.default_rng(21), 2, PRIOR)
    xy, _, _ = simulate_adaptive(apply_world_params(base, params))
    xy[:5, 0, 0] += 0.1
    xy[:5, 1, 0] += 0.2
    theta = params.to_vector(False)[None, :]
    obs = [(Intervention("none"), xy)]
    for stop, removed in [(0, 0), (3, 3), (100, 5)]:
        score = tempered_world_log_likelihood(base, obs, theta, 0.1, striker_prefix_stops=(stop,))
        np.testing.assert_allclose(score, -0.5 * (25 - removed) / len(xy))
