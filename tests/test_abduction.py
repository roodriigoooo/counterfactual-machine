"""Unit, reflection-invariance, bijection, likelihood, and SNIS tests for Phase 2A abduction."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from counterfactual.abduction_model import (
    EventGraphAbducer,
    gaussian_cholesky_log_prob,
    infer_gnn_snis,
    infer_map_opt,
    infer_prior_is,
    logit_to_params,
    logit_uniform_log_prior,
    nll_cholesky_loss,
    params_to_logit,
    predict_posterior,
    rollout_posterior_edits,
)
from counterfactual.abduction_world import (
    encode_abduction_graph,
    observe_original_drop,
    prior_bounds,
    sample_true_params,
)
from counterfactual.edit_manifold import interior_grid
from counterfactual.relay_encounter import load
from counterfactual.relay_forecast import layout


def _mirror(world):
    scene = world.scene
    w = scene.world[0]
    ball = scene.ball.model_copy(
        update={
            "position": (w - scene.ball.position[0], scene.ball.position[1]),
            "velocity": (-scene.ball.velocity[0], scene.ball.velocity[1]),
            "angular_velocity": -scene.ball.angular_velocity,
        }
    )
    bumper = scene.bumper.model_copy(
        update={"position": (w - scene.bumper.position[0], scene.bumper.position[1])}
    )
    segs = tuple(
        s.model_copy(update={"a": (w - s.b[0], s.b[1]), "b": (w - s.a[0], s.a[1])})
        for s in scene.segments
    )
    recv = world.receiver.model_copy(
        update={
            "position": (w - world.receiver.position[0], world.receiver.position[1]),
            "velocity": (-world.receiver.velocity[0], world.receiver.velocity[1]),
            "angular_velocity": -world.receiver.angular_velocity,
        }
    )
    return replace(
        world,
        direction=-world.direction,
        receiver=recv,
        scene=scene.model_copy(update={"ball": ball, "bumper": bumper, "segments": segs}),
    )


def test_logit_bijection_and_density_normalization():
    cfg = load(Path("configs/counterfactual-abduction.json"))
    lo, hi = prior_bounds(cfg)
    theta = np.array([[0.8, 0.9, 1.2], [2.1, 0.65, 0.45]])
    eta = params_to_logit(theta, lo, hi)
    back = logit_to_params(eta, lo, hi)
    assert np.allclose(theta, back, atol=1e-12)

    # Check Gaussian Cholesky log-prob matches PyTorch MultivariateNormal exactly
    mu = np.array([0.2, -0.5, 0.1])
    tril = np.array([[0.7, 0.0, 0.0], [0.2, 0.5, 0.0], [-0.1, 0.15, 0.6]])
    lp_np = gaussian_cholesky_log_prob(eta, mu, tril)
    dist = torch.distributions.MultivariateNormal(
        torch.as_tensor(mu), scale_tril=torch.as_tensor(tril)
    )
    lp_th = dist.log_prob(torch.as_tensor(eta)).numpy()
    assert np.allclose(lp_np, lp_th, atol=1e-11)

    # Check uniform prior log-density peaks at eta=0 (midpoint)
    assert logit_uniform_log_prior(np.zeros(3)) > logit_uniform_log_prior(np.array([1.5, 0.0, 0.0]))


def test_abduction_graph_is_reflection_invariant():
    cfg = load(Path("configs/counterfactual-abduction.json"))
    w = layout(170000, True)
    wm = _mirror(w)
    params = sample_true_params(170000, cfg)
    obs = observe_original_drop(w, params, 170000, cfg)
    # Mirror the observed positions cleanly
    obs_m = obs["obs_xy"].copy()
    obs_m[..., 0] = w.scene.world[0] - obs_m[..., 0]

    g1 = encode_abduction_graph(w, obs["obs_xy"], cfg)
    g2 = encode_abduction_graph(wm, obs_m, cfg)

    assert np.allclose(g1["seq"], g2["seq"], atol=1e-5)
    assert np.allclose(g1["geom"], g2["geom"], atol=1e-6)
    assert np.allclose(g1["node_feats"], g2["node_feats"], atol=1e-5)
    assert np.array_equal(g1["node_mask"], g2["node_mask"])
    assert np.allclose(g1["adj"], g2["adj"], atol=1e-6)


def test_abducer_forward_and_inference_engines():
    cfg = load(Path("configs/counterfactual-abduction.json"))
    w = layout(170001, True)
    params = sample_true_params(170001, cfg)
    obs = observe_original_drop(w, params, 170001, cfg)
    g = encode_abduction_graph(w, obs["obs_xy"], cfg)

    model = EventGraphAbducer()
    mu, tril = predict_posterior(model, g)
    assert mu.shape == (3,)
    assert tril.shape == (3, 3)
    assert np.all(np.diag(tril) > 0)

    # Check NLL loss is finite and differentiable
    eta = torch.as_tensor(params_to_logit(params, *prior_bounds(cfg)), dtype=torch.float32)[None, :]
    mu_t, tril_t = model(
        torch.as_tensor(g["seq"])[None],
        torch.as_tensor(g["geom"])[None],
        torch.as_tensor(g["node_feats"])[None],
        torch.as_tensor(g["node_spans"], dtype=torch.long)[None],
        torch.as_tensor(g["node_mask"])[None],
        torch.as_tensor(g["adj"])[None],
    )
    loss = nll_cholesky_loss(eta, mu_t, tril_t)
    assert torch.isfinite(loss)
    loss.backward()

    # Check all matched inference engines produce valid normalized weights and counterfactual rollouts
    t_is, w_is, ess_is = infer_prior_is(w, obs["obs_xy"], cfg, seed=1)
    assert t_is.shape == (cfg["abduction_budget"], 3)
    assert np.isclose(w_is.sum(), 1.0) and ess_is >= 1.0

    t_map, w_map, _ = infer_map_opt(w, obs["obs_xy"], cfg, seed=1)
    assert t_map.shape == (1, 3) and np.isclose(w_map.sum(), 1.0)

    t_snis, w_snis, ess_snis, _ = infer_gnn_snis(model, g, w, obs["obs_xy"], cfg, seed=1)
    assert t_snis.shape == (cfg["abduction_budget"], 3)
    assert np.isclose(w_snis.sum(), 1.0) and ess_snis >= 1.0

    grid = interior_grid(w, 5, cfg["epsilon_m"])
    ro = rollout_posterior_edits(w, grid, t_snis[:4], np.full(4, 0.25))
    assert ro["mean_path"].shape == (5, 121, 2, 2)
    assert ro["mean_travel"].shape == (5,)
    assert np.all(ro["sd_travel"] >= 0.0)
