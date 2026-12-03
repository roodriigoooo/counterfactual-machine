from dataclasses import replace

import numpy as np
import torch

from counterfactual.entity_abducer import (
    EntityEventGraphAbducer, encode_world_drop, logit_uniform_log_prior_vec, logit_vec_to_params,
    params_to_logit_vec, predict_world_posterior, world_block_nll_loss,
)
from counterfactual.world_engine import WorldParams, apply_world_params, simulate_pymunk
from counterfactual.world_scenarios import (
    DEFAULT_PRIOR, generate_cascade_world, observe_world_drop, prior_bounds_world, sample_world_params,
)
from counterfactual.world_smc import (
    infer_world_gnn_smc, rollout_world_posterior, select_multidof_eig_probe,
    tempered_world_log_likelihood, trajectory_tube,
)


def test_unknown_mass_scale_is_not_observable():
    world, _ = generate_cascade_world(390022, 6)
    prior = dict(DEFAULT_PRIOR, striker_mass=None)
    p = sample_world_params(np.random.default_rng(123), 6, prior)
    assert p.masses[0] != world.bodies[0].mass
    assert WorldParams.from_vector(p.to_vector(False), 6) == p
    scaled = replace(p, masses=tuple(2 * m for m in p.masses))
    x, pairs = simulate_pymunk(apply_world_params(world, p))
    y, other = simulate_pymunk(apply_world_params(world, scaled))
    assert pairs and pairs == other
    np.testing.assert_allclose(x, y, atol=1e-10)


def test_full_mass_three_drop_proposal_likelihood_and_tube():
    torch.manual_seed(12)
    prior = dict(DEFAULT_PRIOR, striker_mass=None)
    world, menu = generate_cascade_world(390032, 6)
    truth = sample_world_params(np.random.default_rng(37), 6, prior)
    edits = [menu[i] for i in (0, 3, 13)]
    observations = [(e, observe_world_drop(world, truth, e, 911 + i)["obs_xy"]) for i, e in enumerate(edits)]
    drops = [encode_world_drop(world, e, xy, prior) for e, xy in observations]
    cfg = dict(hidden=16, mp_rounds=2, contact_features=True, smc_round1_particles=6,
               smc_round2_particles=6, defensive_prior_weight_r1=0.5, defensive_prior_weight_r2=0.2)
    model = EntityEventGraphAbducer.from_config(cfg)
    mus, trils = model.forward_world_drops(drops)
    assert [len(mu) for mu in mus] == [2] + [3] * 6
    lo, hi = prior_bounds_world(6, prior)
    eta = torch.tensor(params_to_logit_vec(truth.to_vector(False), lo, hi), dtype=torch.float32)
    loss = world_block_nll_loss(eta, mus, trils)
    loss.backward()
    assert model.body_head[-1].weight.grad.norm() > 0
    assert model.static_in[0].weight.grad[:, -3:].norm() > 0
    # contact features follow the 20 original event features, before pooled temporal features
    assert model.event_in[0].weight.grad[:, 20:23].norm() > 0
    q = predict_world_posterior(model, drops)
    perm = predict_world_posterior(model, [drops[i] for i in (2, 0, 1)])
    for group, other in zip(q, perm, strict=True):
        for a, b in zip(group, other, strict=True):
            np.testing.assert_allclose(a, b, atol=2e-6)
    theta, w, ess, _ = infer_world_gnn_smc(world, observations, q, cfg, 0.2, 19, prior)
    assert theta.shape == (12, 20)
    assert np.ptp(theta[:, 2]) > 0 and np.isclose(ess, 1 / (w @ w))
    # Identical repeated observations leave the sqrt(M)-tempered target unchanged.
    ll = tempered_world_log_likelihood(world, observations[:1], theta[:2], 0.2)
    np.testing.assert_allclose(tempered_world_log_likelihood(world, observations[:1] * 3, theta[:2], 0.2), ll)
    ro = rollout_world_posterior(world, edits, theta, w, len(w))
    center, radius = trajectory_tube(ro, 1.5)
    expected = np.average(np.square(ro['paths'] - center).sum(-1), axis=0, weights=w)
    np.testing.assert_allclose(radius, 1.5 * np.maximum(np.sqrt(expected), 0.008))
    idx, _, scores = select_multidof_eig_probe(ro, edits)
    np.testing.assert_allclose(scores, expected[:, :, 1:].mean((1, 2)) + 0.25 * expected[:, :, 0].mean(1))
    assert idx == 1 + np.argmax(scores[1:])


def test_importance_density_does_not_flatten_in_logit_tails():
    eta = np.array([[-20.0], [-13.0], [13.0], [20.0]])
    logp = logit_uniform_log_prior_vec(eta)
    np.testing.assert_allclose(logp, logp[::-1])
    assert logp[0] < logp[1] - 6.9
    assert np.all(np.diff(logit_vec_to_params(eta, np.zeros(1), np.ones(1)), axis=0) > 0)


def test_signed_restitution_preserves_separating_contact_paths():
    """Pair sets alone missed a >10 mm trajectory regression in each of these scenes."""
    from counterfactual.world_engine import apply_intervention, simulate_adaptive

    for seed, n, edit_index in [(430002, 2, 2), (430050, 5, 7)]:
        world, edits = generate_cascade_world(seed, n)
        params = sample_world_params(np.random.default_rng(seed + 777000), n, dict(DEFAULT_PRIOR, striker_mass=None))
        scene = apply_world_params(apply_intervention(world, edits[edit_index]), params)
        actual, events, _ = simulate_adaptive(scene, 1920)
        expected, reference = simulate_pymunk(scene, 1920)
        assert events == reference
        assert np.sqrt(np.square(actual - expected).sum(-1).mean()) < 1e-6
