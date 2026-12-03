"""Procedural N-body cascade world generator, latent priors, and multi-DOF intervention menus.

Generates physically rich, mirror-symmetric multi-stage cascade worlds for N in {2, 3, 4, 5, 6}:
- Uses nominal post-bumper ballistic targeting (zero leakage of true hidden params) so the striker
  reliably triggers billiard/domino chains across upper and lower shelves, while still leaving some
  target bodies untouched on u=0 so active multi-DOF probing discovers genuinely new hidden masses.
- Training worlds use N in {2, 3}; zero-shot OOD test worlds use N in {4, 5}.
"""

from __future__ import annotations

import math

import numpy as np

from .world_engine import (
    GRAVITY_STD,
    BodyMaterial,
    DynamicDisk,
    Intervention,
    StaticDisk,
    StaticSegment,
    WorldParams,
    WorldSpec,
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
    simulate_pymunk,
)

DEFAULT_PRIOR = {
    "gravity_scale": [0.80, 1.20],
    "air_drag": [0.00, 0.50],
    "mass": [0.45, 2.20],
    "restitution": [0.45, 0.95],
    "friction": [0.05, 0.55],
    "striker_mass": 1.0,
}

SEG_RADIUS = 0.010
STATIC_MAT = BodyMaterial(restitution=0.88, friction=0.45)
FLOOR_MAT = BodyMaterial(restitution=0.72, friction=0.55)
WALL_MAT = BodyMaterial(restitution=0.80, friction=0.25)


def prior_bounds_world(n_bodies: int, prior_cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Box in WorldParams order. Set striker_mass to null to infer every mass."""
    cfg = DEFAULT_PRIOR if prior_cfg is None else prior_cfg
    lo = [float(cfg["gravity_scale"][0]), float(cfg["air_drag"][0])]
    hi = [float(cfg["gravity_scale"][1]), float(cfg["air_drag"][1])]
    for i in range(n_bodies):
        if i > 0 or cfg.get("striker_mass", 1.0) is None:
            lo.append(float(cfg["mass"][0]))
            hi.append(float(cfg["mass"][1]))
        lo.extend([float(cfg["restitution"][0]), float(cfg["friction"][0])])
        hi.extend([float(cfg["restitution"][1]), float(cfg["friction"][1])])
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def prior_midpoint_world(n_bodies: int, prior_cfg: dict | None = None) -> WorldParams:
    """Nominal midpoint WorldParams used for nominal rollouts and prior_analytic baseline."""
    cfg = DEFAULT_PRIOR if prior_cfg is None else prior_cfg
    lo, hi = prior_bounds_world(n_bodies, cfg)
    mid = 0.5 * (lo + hi)
    return WorldParams.from_vector(mid, n_bodies, striker_mass=cfg.get("striker_mass", 1.0))


def sample_world_params(rng: np.random.Generator, n_bodies: int, prior_cfg: dict | None = None) -> WorldParams:
    """Sample ground-truth per-body and global latent parameters uniformly from the prior box."""
    cfg = DEFAULT_PRIOR if prior_cfg is None else prior_cfg
    lo, hi = prior_bounds_world(n_bodies, cfg)
    vec = rng.uniform(lo, hi)
    return WorldParams.from_vector(vec, n_bodies, striker_mass=cfg.get("striker_mass", 1.0))


def mirror_world(world: WorldSpec) -> WorldSpec:
    """Reflect a WorldSpec horizontally across x = 0 (exact symmetry)."""
    bodies = tuple(
        DynamicDisk(
            id=b.id,
            position=(-b.position[0], b.position[1]),
            velocity=(-b.velocity[0], b.velocity[1]),
            angular_velocity=-b.angular_velocity,
            radius=b.radius,
            mass=b.mass,
            material=b.material,
        )
        for b in world.bodies
    )
    bumpers = tuple(
        StaticDisk(id=b.id, position=(-b.position[0], b.position[1]), radius=b.radius, material=b.material)
        for b in world.bumpers
    )
    segments = tuple(
        StaticSegment(
            id=s.id,
            a=(-s.b[0], s.b[1]),
            b=(-s.a[0], s.a[1]),
            radius=s.radius,
            material=s.material,
            role=s.role,
        )
        for s in world.segments
    )
    return WorldSpec(
        bodies=bodies,
        bumpers=bumpers,
        segments=segments,
        gravity=(-world.gravity[0], world.gravity[1]),
        air_drag=world.air_drag,
        horizon=world.horizon,
        seed=world.seed,
        direction=-world.direction,
    )


def build_intervention_menu(world: WorldSpec) -> list[Intervention]:
    """Construct a deterministic 15-element multi-DOF intervention grid for any N-body cascade world.

    Edit 0 is always the passive identity observation ("none").
    Edits 1..6: 2D (dx, dy) shifts of bumper_0.
    Edits 7..10: angle + shift (dtheta, dx) pose edits of ramp_0.
    Edits 11..14: 2D launch velocity nudges (dvx, dvy) of body_0.
    """
    d = float(world.direction)
    return [
        Intervention(kind="none", label="base"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=-0.040 * d, dy=0.0, label="bmp_dx-40"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=-0.020 * d, dy=0.025, label="bmp_dx-20_dy+25"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=0.0, dy=0.038, label="bmp_dy+38"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=0.0, dy=-0.038, label="bmp_dy-38"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=0.020 * d, dy=-0.025, label="bmp_dx+20_dy-25"),
        Intervention(kind="bumper_xy", target_id="bumper_0", dx=0.040 * d, dy=0.0, label="bmp_dx+40"),
        Intervention(kind="segment_pose", target_id="ramp_0", dx=-0.030 * d, dtheta=-0.24 * d, label="ramp_tilt-"),
        Intervention(kind="segment_pose", target_id="ramp_0", dx=0.0, dtheta=-0.12 * d, label="ramp_tilt-s"),
        Intervention(kind="segment_pose", target_id="ramp_0", dx=0.0, dtheta=0.14 * d, label="ramp_tilt+s"),
        Intervention(kind="segment_pose", target_id="ramp_0", dx=0.030 * d, dtheta=0.26 * d, label="ramp_tilt+"),
        Intervention(kind="launch_vel", target_id="body_0", dvx=-0.26 * d, dvy=0.16, label="vel_slow_hi"),
        Intervention(kind="launch_vel", target_id="body_0", dvx=-0.14 * d, dvy=-0.14, label="vel_slow_lo"),
        Intervention(kind="launch_vel", target_id="body_0", dvx=0.18 * d, dvy=0.16, label="vel_fast_hi"),
        Intervention(kind="launch_vel", target_id="body_0", dvx=0.30 * d, dvy=-0.12, label="vel_fast_lo"),
    ]


def _trace_striker_post_bumper(striker: DynamicDisk, bumper: StaticDisk, nom: WorldParams) -> tuple[float, float, float] | None:
    """Fast 0.8s nominal striker+bumper trace to locate where the deflected striker arrives horizontally."""
    probe_world = WorldSpec(
        bodies=(striker,),
        bumpers=(bumper,),
        segments=(StaticSegment("floor", (-0.95, 0.0), (0.95, 0.0), SEG_RADIUS, FLOOR_MAT),),
        gravity=(0.0, -GRAVITY_STD * nom.gravity_scale),
        air_drag=nom.air_drag,
        horizon=0.85,
        seed=0,
        direction=1.0,
    )
    path, _, evs = simulate_adaptive(probe_world, hz=1920, record_events=True)
    bmp_ev = next((e for e in evs if e.target_id == "bumper_0"), None)
    if bmp_ev is None:
        return None
    f_hit = int(round(bmp_ev.time_s * 60.0))
    # Look 8..22 frames after bumper hit where striker is traveling rightward with y in [0.40, 0.88]
    for f in range(min(f_hit + 10, len(path) - 2), min(f_hit + 24, len(path) - 1)):
        x, y = float(path[f, 0, 0]), float(path[f, 0, 1])
        vx = float(path[f + 1, 0, 0] - path[f, 0, 0]) * 60.0
        if vx > 0.35 and 0.02 <= x <= 0.42 and 0.42 <= y <= 0.84:
            return x, y, vx
    return None


def _sample_raw_cascade(rng: np.random.Generator, n_bodies: int, seed: int) -> WorldSpec | None:
    """Sample one canonical right-moving N-body cascade layout aimed via nominal bumper rebound."""
    if n_bodies < 2 or n_bodies > 6:
        raise ValueError(f"Supported n_bodies in [2, 6], got {n_bodies}")

    nom = prior_midpoint_world(n_bodies)
    mat_nom = BodyMaterial(restitution=nom.restitutions[0], friction=nom.frictions[0])

    # Striker (body 0)
    r0 = float(rng.uniform(0.040, 0.044))
    x0 = float(rng.uniform(-0.72, -0.60))
    y0 = float(rng.uniform(0.88, 0.98))
    vx0 = float(rng.uniform(1.10, 1.48))
    vy0 = float(rng.uniform(-0.15, 0.20))
    striker = DynamicDisk("body_0", (x0, y0), (vx0, vy0), 0.0, r0, 1.0, mat_nom)

    # Primary movable bumper placed directly under the striker's initial descent arc (t ~ 0.24..0.33 s)
    t_hit = float(rng.uniform(0.24, 0.32))
    xh = x0 + vx0 * t_hit
    yh = y0 + vy0 * t_hit - 0.5 * GRAVITY_STD * t_hit * t_hit
    bmp_r = float(rng.uniform(0.048, 0.056))
    # Slight leftward/downward offset so striker rebounds strongly rightward & slightly upward
    bx = float(np.clip(xh - rng.uniform(0.015, 0.045), -0.44, -0.14))
    by = float(np.clip(yh - r0 - bmp_r + rng.uniform(-0.010, 0.025), 0.44, 0.78))
    bumper0 = StaticDisk("bumper_0", (bx, by), bmp_r, STATIC_MAT)

    aim = _trace_striker_post_bumper(striker, bumper0, nom)
    if aim is None:
        return None
    ax_hit, ay_hit, _ = aim

    # Arena boundaries: flat floor + side walls
    segments = [
        StaticSegment("floor", (-0.92, 0.0), (0.92, 0.0), SEG_RADIUS, FLOOR_MAT, "support"),
        StaticSegment("wall_l", (-0.92, 0.0), (-0.92, 1.25), SEG_RADIUS, WALL_MAT, "wall"),
        StaticSegment("wall_r", (0.92, 0.0), (0.92, 1.25), SEG_RADIUS, WALL_MAT, "wall"),
    ]
    bumpers = [bumper0]
    bodies = [striker]

    def _rest_y(y_shelf: float, r_disk: float) -> float:
        return y_shelf + r_disk + SEG_RADIUS - 0.0004

    # Upper horizontal shelf directly aligned with post-bumper striker arc!
    # Small random vertical jitter [-0.035, +0.045] means ~65-75% of base drops trigger upper chain,
    # while ~25-35% miss onto the lower tier (giving active multi-DOF probing huge causal discovery value!).
    r1 = float(rng.uniform(0.039, 0.043))
    y_top = float(np.clip(ay_hit - r1 - SEG_RADIUS + rng.uniform(-0.035, 0.045), 0.42, 0.72))
    x_top_l = float(np.clip(ax_hit - rng.uniform(0.05, 0.11), bx + bmp_r + 0.06, 0.30))
    x_top_r = float(np.clip(x_top_l + (0.56 if n_bodies >= 3 else 0.46), x_top_l + 0.36, 0.78))
    segments.append(StaticSegment("shelf_top", (x_top_l, y_top), (x_top_r, y_top), SEG_RADIUS, STATIC_MAT, "support"))

    # Movable angled deflector ramp positioned below the upper shelf entrance/exit to feed lower tier
    ramp_cx = float(np.clip(x_top_l - rng.uniform(0.04, 0.12), -0.18, 0.18))
    ramp_cy = float(np.clip(y_top - rng.uniform(0.18, 0.24), 0.18, 0.38))
    ramp_half = float(rng.uniform(0.11, 0.14))
    ramp_angle = float(rng.uniform(-0.34, -0.06))  # slopes downward-right to funnel balls onto shelf_low/floor!
    rc, rs = math.cos(ramp_angle), math.sin(ramp_angle)
    segments.append(
        StaticSegment(
            "ramp_0",
            (ramp_cx - ramp_half * rc, ramp_cy - ramp_half * rs),
            (ramp_cx + ramp_half * rc, ramp_cy + ramp_half * rs),
            SEG_RADIUS,
            STATIC_MAT,
        )
    )

    # Lower shelf (present for N >= 4, and 50% of N == 3)
    use_low = n_bodies >= 4 or (n_bodies == 3 and bool(rng.integers(0, 2)))
    y_low = float(np.clip(min(y_top - 0.24, ramp_cy - 0.06), 0.15, 0.28))
    x_low_l = float(np.clip(ramp_cx + ramp_half * 0.6 + 0.04, 0.08, 0.30))
    x_low_r = float(np.clip(x_low_l + 0.56, x_low_l + 0.38, 0.86))
    if use_low:
        segments.append(StaticSegment("shelf_low", (x_low_l, y_low), (x_low_r, y_low), SEG_RADIUS, STATIC_MAT, "support"))

    # Place target bodies cleanly so billiard/domino chain reactions propagate!
    if n_bodies == 2:
        x1 = float(np.clip(ax_hit + rng.uniform(0.02, 0.10), x_top_l + 0.06, x_top_r - 0.10))
        bodies.append(DynamicDisk("body_1", (x1, _rest_y(y_top, r1)), (0.0, 0.0), 0.0, r1, 1.0, mat_nom))
    elif n_bodies == 3:
        r2 = float(rng.uniform(0.039, 0.043))
        x1 = float(np.clip(ax_hit + rng.uniform(0.01, 0.08), x_top_l + 0.06, x_top_r - 0.24))
        bodies.append(DynamicDisk("body_1", (x1, _rest_y(y_top, r1)), (0.0, 0.0), 0.0, r1, 1.0, mat_nom))
        if use_low:
            # Split-tier: body_1 on shelf_top, body_2 on shelf_low right after ramp_0 exit
            x2 = float(np.clip(x_low_l + rng.uniform(0.07, 0.16), x_low_l + 0.06, x_low_r - 0.10))
            bodies.append(DynamicDisk("body_2", (x2, _rest_y(y_low, r2)), (0.0, 0.0), 0.0, r2, 1.0, mat_nom))
        else:
            # Inline billiard chain on shelf_top: striker -> body_1 -> body_2!
            x2 = float(np.clip(x1 + rng.uniform(0.11, 0.17), x1 + r1 + r2 + 0.03, x_top_r - 0.08))
            bodies.append(DynamicDisk("body_2", (x2, _rest_y(y_top, r2)), (0.0, 0.0), 0.0, r2, 1.0, mat_nom))
    elif n_bodies == 4:
        r2, r3 = float(rng.uniform(0.038, 0.042)), float(rng.uniform(0.038, 0.042))
        x1 = float(np.clip(ax_hit + rng.uniform(0.01, 0.07), x_top_l + 0.06, x_top_r - 0.26))
        x2 = float(np.clip(x1 + rng.uniform(0.11, 0.16), x1 + r1 + r2 + 0.03, x_top_r - 0.08))
        x3 = float(np.clip(x_low_l + rng.uniform(0.07, 0.17), x_low_l + 0.06, x_low_r - 0.10))
        bodies.append(DynamicDisk("body_1", (x1, _rest_y(y_top, r1)), (0.0, 0.0), 0.0, r1, 1.0, mat_nom))
        bodies.append(DynamicDisk("body_2", (x2, _rest_y(y_top, r2)), (0.0, 0.0), 0.0, r2, 1.0, mat_nom))
        bodies.append(DynamicDisk("body_3", (x3, _rest_y(y_low, r3)), (0.0, 0.0), 0.0, r3, 1.0, mat_nom))
    else:
        # N == 5 (Zero-Shot OOD!): 2-ball billiard chain on shelf_top + 2-ball chain on shelf_low!
        r2, r3, r4 = [float(rng.uniform(0.037, 0.041)) for _ in range(3)]
        x1 = float(np.clip(ax_hit + rng.uniform(0.01, 0.07), x_top_l + 0.06, x_top_r - 0.25))
        x2 = float(np.clip(x1 + rng.uniform(0.11, 0.15), x1 + r1 + r2 + 0.028, x_top_r - 0.08))
        x3 = float(np.clip(x_low_l + rng.uniform(0.06, 0.14), x_low_l + 0.06, x_low_r - 0.24))
        x4 = float(np.clip(x3 + rng.uniform(0.11, 0.16), x3 + r3 + r4 + 0.028, x_low_r - 0.08))
        bodies.append(DynamicDisk("body_1", (x1, _rest_y(y_top, r1)), (0.0, 0.0), 0.0, r1, 1.0, mat_nom))
        bodies.append(DynamicDisk("body_2", (x2, _rest_y(y_top, r2)), (0.0, 0.0), 0.0, r2, 1.0, mat_nom))
        bodies.append(DynamicDisk("body_3", (x3, _rest_y(y_low, r3)), (0.0, 0.0), 0.0, r3, 1.0, mat_nom))
        bodies.append(DynamicDisk("body_4", (x4, _rest_y(y_low, r4)), (0.0, 0.0), 0.0, r4, 1.0, mat_nom))
        if n_bodies == 6:
            r5 = float(rng.uniform(0.037, 0.041))
            x5 = float(rng.uniform(0.02, 0.28))
            bodies.append(DynamicDisk("body_5", (x5, _rest_y(0.0, r5)), (0.0, 0.0), 0.0, r5, 1.0, mat_nom))

    world = WorldSpec(
        bodies=tuple(bodies),
        bumpers=tuple(bumpers),
        segments=tuple(segments),
        gravity=(0.0, -GRAVITY_STD),
        air_drag=0.0,
        horizon=2.0,
        seed=seed,
        direction=1.0,
    )
    if bool(rng.integers(0, 2)):
        world = mirror_world(world)
    return world


def _geometry_valid(world: WorldSpec) -> bool:
    """Verify no initial overlaps between bodies, bumpers, or non-supporting segments."""
    for i in range(world.n_bodies):
        bi = world.bodies[i]
        for j in range(i + 1, world.n_bodies):
            bj = world.bodies[j]
            if math.hypot(bi.position[0] - bj.position[0], bi.position[1] - bj.position[1]) < bi.radius + bj.radius + 0.015:
                return False
        for bmp in world.bumpers:
            if math.hypot(bi.position[0] - bmp.position[0], bi.position[1] - bmp.position[1]) < bi.radius + bmp.radius + 0.02:
                return False
        for seg in world.segments:
            ax, ay = seg.a
            bx, by = seg.b
            abx, aby = bx - ax, by - ay
            ab2 = max(abx * abx + aby * aby, 1e-12)
            t = max(0.0, min(1.0, ((bi.position[0] - ax) * abx + (bi.position[1] - ay) * aby) / ab2))
            cx, cy = ax + t * abx, ay + t * aby
            dist = math.hypot(bi.position[0] - cx, bi.position[1] - cy)
            min_d = bi.radius + seg.radius
            is_flat_support = abs(ay - by) < 1e-9 and bi.position[1] > ay and abs(dist - min_d) < 0.004
            if not is_flat_support and dist < min_d + 0.015:
                return False
    for bmp in world.bumpers:
        for seg in world.segments:
            ax, ay = seg.a
            bx, by = seg.b
            abx, aby = bx - ax, by - ay
            ab2 = max(abx * abx + aby * aby, 1e-12)
            t = max(0.0, min(1.0, ((bmp.position[0] - ax) * abx + (bmp.position[1] - ay) * aby) / ab2))
            cx, cy = ax + t * abx, ay + t * aby
            if math.hypot(bmp.position[0] - cx, bmp.position[1] - cy) < bmp.radius + seg.radius + 0.015:
                return False
    return True


def generate_cascade_world(
    seed: int,
    n_bodies: int,
    *,
    require_interactive: bool = True,
    max_attempts: int = 45,
) -> tuple[WorldSpec, list[Intervention]]:
    """Deterministically generate a valid, richly interactive N-body cascade world and its 15-edit menu."""
    rng = np.random.default_rng(seed)
    nom = prior_midpoint_world(n_bodies)
    best_world = None
    best_menu = None
    best_score = -1

    for _attempt in range(max_attempts):
        world = _sample_raw_cascade(rng, n_bodies, seed)
        if world is None or not _geometry_valid(world):
            continue
        menu = build_intervention_menu(world)
        if not require_interactive:
            return world, menu

        # Check nominal cascade richness across a fast 6-edit probe subset (zero leakage!)
        touched_all = set()
        touched_base = set()
        total_pairs = 0
        probe_indices = [0, 1, 3, 4, 7, 13]
        for idx in probe_indices:
            w_ed = apply_world_params(apply_intervention(world, menu[idx]), nom)
            _, fp, _ = simulate_adaptive(w_ed, hz=1920, record_events=False)
            for i, j in fp.keys():
                touched_all.add(i)
                touched_all.add(j)
                if idx == 0:
                    touched_base.add(i)
                    touched_base.add(j)
            total_pairs += len(fp)

        # Require multi-body cascade across menu (and prefer worlds where base hits >=1 target OR edits switch tiers)
        score = len(touched_all) * 15 + len(touched_base) * 8 + total_pairs
        if score > best_score:
            best_score = score
            best_world = world
            best_menu = menu
        need_all = min(n_bodies, 2 if n_bodies == 2 else (3 if n_bodies == 3 else 4))
        if len(touched_all) >= need_all and total_pairs >= (3 if n_bodies == 2 else 5):
            return world, menu

    if best_world is None:
        raise RuntimeError(f"Failed to generate valid cascade world for seed={seed}, n_bodies={n_bodies}")
    return best_world, best_menu


def observe_world_drop(
    base_world: WorldSpec,
    true_params: WorldParams,
    edit: Intervention,
    obs_seed: int,
    sigma_obs_m: float = 0.004,
    hz: int = 1920,
) -> dict:
    """Run one ground-truth Pymunk drop at `edit` and return noisy 60 Hz positions and pair contacts."""
    w_true = apply_world_params(apply_intervention(base_world, edit), true_params)
    clean_xy, first_pairs = simulate_pymunk(w_true, hz=hz)
    rng = np.random.default_rng(obs_seed)
    obs_xy = clean_xy + rng.normal(0.0, sigma_obs_m, size=clean_xy.shape)
    touched = sorted({b for pair in first_pairs.keys() for b in pair})
    return {
        "edit": edit,
        "obs_xy": obs_xy,
        "clean_xy": clean_xy,
        "first_pairs": first_pairs,
        "touched_bodies": touched,
    }
