"""Fast release-conditioned draws and an optional simulator-corrected update."""

from dataclasses import dataclass

import numpy as np

from .collision_factors import (
    contact_windows,
    draw_masses,
    edge_potentials,
    mass_forest,
    momentum_potentials,
)
from .launch_inference import LaunchPosterior, infer_launch
from .world_scenarios import prior_bounds_world
from .world_smc import (
    _latin_hypercube,
    _normalize_log_weights,
    tempered_world_log_likelihood,
)


@dataclass(frozen=True)
class Evidence:
    launch: LaunchPosterior
    windows: dict


def encode_evidence(world, observations, cfg):
    return Evidence(
        infer_launch(world, observations, cfg["prior"], cfg["sigma"]),
        contact_windows(world, observations, cfg["sigma"]),
    )


def infer_factors(world, observations, evidence, head, cfg, seed, *, correct):
    """Integrate edge messages once, then sample joint physical worlds.

    Direct decoding uses the estimated mass factors as a modular posterior.
    In the corrected arm they only steer the proposal. The ratio correction
    cancels those factors before using the residual trajectory observations.
    """
    if cfg["prior"].get("striker_mass", 1.0) is not None:
        raise ValueError("Mass factors require a free common scale")
    n = world.n_bodies
    count = cfg["particles"] if correct else cfg["keep"]
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds_world(n, cfg["prior"])
    samples = _latin_hypercube(rng, count, lo, hi)
    samples[:, [0, 1, 3, 4]] = evidence.launch.sample(rng, count)
    correction = np.zeros(count)
    if head is not None and evidence.windows:
        bounds = cfg["prior"]["mass"]
        if head == "momentum":
            factors = momentum_potentials(evidence.windows, bounds, cfg["sigma"])
        else:
            factors = edge_potentials(head, evidence.windows)
        forest = mass_forest(n, factors, bounds, cfg["mass_cells"])
        uniforms = (samples[:, 2::3] - bounds[0]) / (bounds[1] - bounds[0])
        samples[:, 2::3], correction = draw_masses(
            forest,
            uniforms,
            bounds,
            cfg["prior_draws"] if correct else 0,
        )
    if not correct:
        return samples, np.full(count, 1 / count), float(count)
    log_loss = tempered_world_log_likelihood(
        world,
        observations,
        samples,
        cfg["temperature"],
        striker_prefix_stops=evidence.launch.stops,
    )
    weights, ess = _normalize_log_weights(log_loss + correction)
    return samples, weights, ess
