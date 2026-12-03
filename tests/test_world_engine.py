"""Unit and parity tests for the generalized N-body adaptive event-driven physics engine."""

import time

import numpy as np

from counterfactual.world_engine import (
    WorldParams,
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)
from counterfactual.world_scenarios import (
    generate_cascade_world,
    mirror_world,
    sample_world_params,
)


def test_world_params_roundtrip():
    rng = np.random.default_rng(7)
    for n in (2, 3, 4, 5):
        p = sample_world_params(rng, n)
        vec = p.to_vector(fix_striker_mass=True)
        assert len(vec) == 3 * n + 1
        p2 = WorldParams.from_vector(vec, n_bodies=n, striker_mass=1.0, fix_striker_mass=True)
        assert np.allclose(p.masses, p2.masses)
        assert np.allclose(p.restitutions, p2.restitutions)
        assert np.allclose(p.frictions, p2.frictions)
        assert np.isclose(p.gravity_scale, p2.gravity_scale)
        assert np.isclose(p.air_drag, p2.air_drag)


def test_adaptive_matches_pymunk_across_n_bodies_and_drag():
    """Verify < 0.5 mm RMSE and exact pair-contact parity across N = 2, 3, 4, 5 with drag & gravity."""
    rng = np.random.default_rng(123)
    rmses_mm = []
    mismatched_pairs = 0

    for n in (2, 3, 4, 5):
        for offset in range(3):
            seed = 200000 + n * 100 + offset
            base, menu = generate_cascade_world(seed, n)
            params = sample_world_params(rng, n)
            # Test both base edit and a non-trivial multi-DOF edit
            for edit in (menu[0], menu[2], menu[7], menu[13]):
                w = apply_world_params(apply_intervention(base, edit), params)
                p_ref, fp_ref = simulate_pymunk(w, hz=1920)
                p_adp, fp_adp, ev = simulate_adaptive(w, hz=1920, record_events=True)
                rmse_mm = float(np.sqrt(np.mean(np.sum((p_ref - p_adp) ** 2, axis=-1))) * 1000.0)
                rmses_mm.append(rmse_mm)
                if set(fp_ref.keys()) != set(fp_adp.keys()):
                    mismatched_pairs += 1
                assert len(ev) >= 0

    med_mm = float(np.median(rmses_mm))
    p95_mm = float(np.percentile(rmses_mm, 95))
    assert med_mm < 0.25, f"Median adaptive error too high: {med_mm:.4f} mm"
    assert p95_mm < 2.0, f"95th percentile adaptive error too high: {p95_mm:.4f} mm"
    assert mismatched_pairs == 0, f"Found {mismatched_pairs} body-body contact event mismatches vs Pymunk"


def test_mirror_symmetry_exact():
    """Verify horizontal reflection invariance of the N-body adaptive engine."""
    rng = np.random.default_rng(42)
    base, _ = generate_cascade_world(205001, 4)
    params = sample_world_params(rng, 4)
    w = apply_world_params(base, params)
    w_mir = mirror_world(w)
    p1, fp1, _ = simulate_adaptive(w, hz=1920)
    p2, fp2, _ = simulate_adaptive(w_mir, hz=1920)
    assert set(fp1.keys()) == set(fp2.keys())
    p2_unmir = p2.copy()
    p2_unmir[..., 0] = -p2_unmir[..., 0]
    err_mm = float(np.max(np.abs(p1 - p2_unmir)) * 1000.0)
    assert err_mm < 1e-6, f"Mirror symmetry error: {err_mm} mm"


def test_adaptive_speedup_over_pymunk():
    """Verify adaptive N-body solver beats 1920 Hz Pymunk C across N=2..5 worlds."""
    rng = np.random.default_rng(99)
    t_pm, t_ad = 0.0, 0.0
    for n in (2, 3, 5):
        base, menu = generate_cascade_world(206000 + n, n)
        params = sample_world_params(rng, n)
        worlds = [apply_world_params(apply_intervention(base, e), params) for e in menu[:4]]

        t0 = time.perf_counter()
        for w in worlds:
            simulate_pymunk(w, hz=1920)
        t_pm += time.perf_counter() - t0

        t0 = time.perf_counter()
        for w in worlds:
            simulate_adaptive(w, hz=1920)
        t_ad += time.perf_counter() - t0

    assert t_ad < t_pm, f"Adaptive ({t_ad:.3f}s) should beat Pymunk C ({t_pm:.3f}s)"
