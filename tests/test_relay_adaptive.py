"""Contract, parity, invariance and event-graph tests for the adaptive 1920/3840 Hz relay solver."""

from dataclasses import replace

import numpy as np
import pytest

from counterfactual.relay_adaptive import adaptive_forecast
from counterfactual.relay_forecast import layout
from counterfactual.relay_world import release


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


@pytest.mark.parametrize(
    "seed,edit",
    [
        (123019, 0.015),  # archived rounded-end miss
        (153018, -0.015),  # simultaneous shelf + receiver 3-body contact
        (153018, -0.045),  # face bounce where routed blew up
        (153023, -0.075),  # pre-shelf direct receiver impact on shelf
    ],
)
def test_adaptive_matches_pymunk_1920_on_hard_cases(seed, edit):
    world = layout(seed, True)
    ref_xy, ref_ev, ref_travel = release(world, edit, 1920)
    ref60 = ref_xy[::32]

    path, pair, travel, residual, events = adaptive_forecast(
        world, [edit], world.receiver.mass, 1920, record_events=True
    )
    rmse_s = 1000.0 * np.sqrt(((path[0, :, 0] - ref60[:, 0]) ** 2).sum(-1).mean())
    rmse_r = 1000.0 * np.sqrt(((path[0, :, 1] - ref60[:, 1]) ** 2).sum(-1).mean())

    assert rmse_s < 0.05
    assert rmse_r < 0.05
    assert abs(travel[0] - ref_travel) < 1e-4
    assert (pair[0] >= 0) == ("transfer" in ref_ev)
    assert residual < 1e-12
    assert len(events) >= 2


def test_reflection_equivariance_and_batch_independence():
    world = layout(160000, True)
    mirrored = _mirror(world)
    grid = np.array([-0.06, 0.0, 0.045])

    p1, pair1, tr1, _ = adaptive_forecast(world, grid, world.receiver.mass, 1920)
    p2, pair2, tr2, _ = adaptive_forecast(mirrored, -grid, mirrored.receiver.mass, 1920)

    w = world.scene.world[0]
    assert np.allclose(p1[..., 0], w - p2[..., 0], atol=1e-9)
    assert np.allclose(p1[..., 1], p2[..., 1], atol=1e-9)
    assert np.array_equal(pair1, pair2)
    assert np.allclose(tr1, tr2, atol=1e-9)

    # Batched per-row parameters must match independent single-row calls
    masses = np.array([0.8, 1.35, 2.0])
    e_scales = np.array([0.85, 1.0, 1.1])
    mu_scales = np.array([0.7, 1.0, 1.25])
    pb, pairb, trb, _ = adaptive_forecast(
        world, grid, masses, 1920, restitution_scale=e_scales, friction_scale=mu_scales
    )
    for i in range(len(grid)):
        pi, pairi, tri, _ = adaptive_forecast(
            world, [grid[i]], [masses[i]], 1920, restitution_scale=[e_scales[i]], friction_scale=[mu_scales[i]]
        )
        assert np.allclose(pb[i], pi[0], atol=1e-12)
        assert pairb[i] == pairi[0]
        assert np.isclose(trb[i], tri[0], atol=1e-12)


def test_event_graph_captures_ordered_relay_contacts():
    world = layout(123019, True)
    _, pair, _, _, events = adaptive_forecast(world, [0.015], world.receiver.mass, 1920, record_events=True)
    targets = [ev.target for ev in events if ev.body_a == 0]
    assert "bumper" in targets
    assert "floor" in targets
    assert "shelf" in targets
    assert "pair" in targets
    # Events must be strictly non-decreasing in tick
    ticks = [ev.tick for ev in events]
    assert ticks == sorted(ticks)
    pair_ev = next(ev for ev in events if ev.target == "pair")
    assert pair_ev.tick == pair[0]
