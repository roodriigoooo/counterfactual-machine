from dataclasses import replace

import numpy as np
import pytest
import torch

from counterfactual.entity_abducer import (
    EntityEventGraphAbducer,
    encode_world_drop,
    predict_world_posterior,
)
from counterfactual.structural_repairs import decisions, select, stencil, travel
from counterfactual.world_engine import Intervention, simulate_adaptive, simulate_pymunk
from counterfactual.world_scenarios import (
    generate_cascade_world,
    observe_world_drop,
    prior_midpoint_world,
)
from counterfactual.world_smc import select_multidof_eig_probe


def test_finite_tolerance_and_choice_ignore_verification_labels():
    edit = Intervention("segment_pose", "ramp_0", dx=0.03, dtheta=0.1)
    near = stencil(
        edit, {"position_m": 0.002, "angle_rad": 0.01, "velocity_m_s": 0.015}
    )
    assert near[0] == edit
    assert len(set(near)) == 9
    assert {(e.dx, e.dy, e.dtheta) for e in near[1:]} == {
        (edit.dx + x, y, edit.dtheta + a)
        for x in [-0.002, 0.002]
        for y in [-0.002, 0.002]
        for a in [-0.01, 0.01]
    }
    bad = dict(
        label="small",
        cost=1,
        mean_m=[0.21, 0.17],
        sd_m=[0.01, 0.01],
        truth_m=[[0.20, 0.11], [0.19, 0.12]],
    )
    good = dict(
        label="large",
        cost=2,
        mean_m=[0.23, 0.22],
        sd_m=[0.01, 0.01],
        truth_m=[[0.24, 0.20], [0.23, 0.21]],
    )
    row = {"initial_travel_m": [0.1, 0.12], "candidates": [bad, good]}
    assert select(row, 0.18, "nominal") == bad
    assert select(row, 0.18, "stencil") == good
    assert select(row, 0.18, "calibrated", 5) is None
    assert decisions([row], 5, 0.18)["nominal"]["robust"] == 0
    assert decisions([row], 5, 0.18)["stencil"]["robust"] == 1
    xy = np.zeros((3, 4, 2, 2))
    xy[:, 1, 1, 0] = [0.1, 0.2, 0.3]
    np.testing.assert_allclose(travel(xy), [0.1, 0.2, 0.3])


def test_static_incidence_and_permutation_on_six_disks():
    world, menu = generate_cascade_world(370007, 6)
    ob = observe_world_drop(world, prior_midpoint_world(6), menu[2], 413)
    d = encode_world_drop(world, menu[2], ob["obs_xy"])
    linked = d["ev_obstacle"] >= 0
    assert d["static_feats"].shape == (len(world.bumpers) + len(world.segments), 9)
    assert linked.any() and not (d["ev_feats"][linked, 0] == 1).any()
    model = EntityEventGraphAbducer(hidden=16, mp_rounds=1)
    perm = np.arange(len(d["static_feats"]))[::-1]
    inverse = np.argsort(perm)
    altered = dict(
        d,
        static_feats=d["static_feats"][perm].copy(),
        ev_obstacle=np.where(linked, inverse[d["ev_obstacle"]], -1),
    )
    a = predict_world_posterior(model, [d, d, altered])
    b = predict_world_posterior(model, [altered, d, d])
    c = predict_world_posterior(model, [d, d, d])
    for blocks in zip(a, b, c, strict=True):
        for first, second, third in zip(*blocks, strict=True):
            np.testing.assert_allclose(first, second, atol=1e-5)
            np.testing.assert_allclose(first, third, atol=1e-5)
    mus, _ = model.forward_world_drops([d])
    sum(m.sum() for m in mus).backward()
    assert torch.count_nonzero(model.static_in[0].weight.grad) > 0


@pytest.mark.parametrize("drag", [1e-10, 2.1e-7, 1e-6, 1e-5])
def test_drag_limit_in_free_flight(drag):
    base, _ = generate_cascade_world(370013, 2)
    world = replace(
        base,
        bumpers=(),
        segments=(),
        bodies=base.bodies[:1],
        air_drag=drag,
        horizon=0.2,
    )
    p, _, _ = simulate_adaptive(world)
    reference, _ = simulate_pymunk(world)
    np.testing.assert_allclose(p, reference, atol=1e-11)


def test_no_eligible_probe():
    edits = [Intervention("none"), Intervention("launch_vel", "body_0", dvx=0.1)]
    ro = {"path_var": np.zeros((2, 2, 2))}
    with pytest.raises(ValueError, match="eligible"):
        select_multidof_eig_probe(ro, edits, {1})
