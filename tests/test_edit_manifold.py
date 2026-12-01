"""Unit, symmetry, CRF inference, and conformal calibration tests for edit_manifold."""

from dataclasses import replace

import numpy as np
import torch

from counterfactual.edit_manifold import (
    branch_nonconformity,
    calibrate_conformal,
    candidate_branches,
    crf_log_partition_and_marginals,
    encode_manifold,
    evaluate_coverage,
    fit_chain_crf,
    interior_grid,
    merge_intervals,
    predict_crf_marginals,
    prediction_sets,
    select_minimal_edit,
)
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


def test_chain_crf_exact_partition_and_marginals():
    # Brute-force check against all 2^5 = 32 binary assignments on a 5-node chain
    rng = np.random.default_rng(42)
    unary = torch.as_tensor(rng.normal(size=(5, 2)), dtype=torch.float64)
    pair = torch.as_tensor(rng.normal(size=(4, 2, 2)), dtype=torch.float64)

    log_z, marg = crf_log_partition_and_marginals(unary, pair)

    scores = []
    bits = []
    for mask in range(32):
        seq = [(mask >> i) & 1 for i in range(5)]
        sc = sum(float(unary[i, seq[i]]) for i in range(5)) + sum(
            float(pair[i, seq[i], seq[i + 1]]) for i in range(4)
        )
        scores.append(sc)
        bits.append(seq)
    scores = np.asarray(scores)
    log_z_ref = float(np.log(np.exp(scores - scores.max()).sum()) + scores.max())
    probs = np.exp(scores - log_z_ref)
    marg_ref = (probs[:, None] * np.asarray(bits)).sum(axis=0)

    assert np.isclose(float(log_z), log_z_ref, atol=1e-11)
    assert np.allclose(marg.numpy(), marg_ref, atol=1e-11)


def test_manifold_features_are_reflection_invariant():
    world = layout(161000, True)
    mirrored = _mirror(world)
    grid = interior_grid(world, 17, 0.005)
    m1 = encode_manifold(world, grid)
    m2 = encode_manifold(mirrored, grid)

    # Under horizontal reflection, shift +u in world equals shift -u in mirrored world,
    # reversing node order i <-> (16 - i) on the symmetric grid.
    assert np.allclose(m1["node_x"], m2["node_x"][::-1], atol=1e-7)
    assert np.allclose(m1["edge_x"], m2["edge_x"][::-1], atol=1e-7)
    assert np.allclose(m1["travel_1920"], m2["travel_1920"][::-1], atol=1e-7)


def test_multibranch_conformal_set_equivalence_and_merge():
    merged = merge_intervals([(0.0, 0.02), (0.015, 0.04), (0.48, 0.52)])
    assert len(merged) == 2
    assert np.isclose(merged[0][1] - merged[0][0] + merged[1][1] - merged[1][0], 0.08)

    # Nonconformity score <= q iff every target lies in the union of intervals
    branches = [[(0.0, 0.01), (0.5, 0.02)], [(0.6, 0.01)]]
    targets = np.array([[0.015, 0.47, 0.53], [0.585, 0.615, 0.60]])
    score = branch_nonconformity(branches, targets)
    assert np.isclose(score, 1.5)
    ok_at, _ = evaluate_coverage(branches, targets, score)
    ok_below, _ = evaluate_coverage(branches, targets, score - 1e-4)
    assert ok_at is True
    assert ok_below is False

    sets, widths, lowers, n_comp = prediction_sets(branches, score)
    assert n_comp[0] == 2  # disconnected bimodal set!
    assert n_comp[1] == 1
    assert np.isclose(lowers[0], 0.0)
    assert np.isclose(lowers[1], 0.585)


def test_conformal_quantile_and_minimal_selection_guard():
    q, rank = calibrate_conformal(np.arange(1, 20, dtype=float), alpha=0.1)
    assert rank == 18
    assert q == 18.0

    grid = np.linspace(-0.1, 0.1, 5)  # [-0.1, -0.05, 0.0, 0.05, 0.1]
    lowers = np.array([0.40, 0.20, 0.50, 0.36, 0.45])
    # With zero excluded (known failure guard), should choose +0.05 (index 3)
    assert select_minimal_edit(grid, lowers, 0.35, zero_idx=2) == 3
    # Without exclusion, chooses 0.0 (index 2)
    assert select_minimal_edit(grid, lowers, 0.35, zero_idx=None) == 2


def test_fit_and_predict_crf_end_to_end():
    manifolds = [encode_manifold(layout(161000 + k, True), interior_grid(layout(161000 + k, True), 17, 0.005)) for k in range(3)]
    labels = [(m["max_nbr_diff"] > 0.04).astype(int) for m in manifolds]
    model = fit_chain_crf(manifolds, labels, reg=0.1)
    probs = predict_crf_marginals(manifolds[0], model)
    assert probs.shape == (17,)
    assert np.all((probs > 0.0) & (probs < 1.0))
    br = candidate_branches(manifolds[0], "crf_multibranch", crf_prob=probs)
    assert len(br) == 17
