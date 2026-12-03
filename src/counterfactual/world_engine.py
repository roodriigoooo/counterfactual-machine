"""Generalized N-body adaptive event-driven 1920/3840 Hz physics engine and Pymunk reference.

Supports arbitrary counts of dynamic disks (N >= 1), static circular bumpers, static capsule
segments (shelves, ramps, deflectors, walls), per-body latent (mass, restitution, friction),
global latent (gravity_scale, air_drag), and multi-DOF counterfactual interventions
(2D bumper shift, ramp shift/rotation, launch velocity nudge).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pymunk

GRAVITY_STD = 9.81
SLOP = 0.001
BIAS_BASE = 0.9


@dataclass(frozen=True)
class BodyMaterial:
    restitution: float
    friction: float


@dataclass(frozen=True)
class DynamicDisk:
    id: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    angular_velocity: float
    radius: float
    mass: float
    material: BodyMaterial


@dataclass(frozen=True)
class StaticDisk:
    id: str
    position: tuple[float, float]
    radius: float
    material: BodyMaterial


@dataclass(frozen=True)
class StaticSegment:
    id: str
    a: tuple[float, float]
    b: tuple[float, float]
    radius: float
    material: BodyMaterial
    role: str = "deflector"


@dataclass(frozen=True)
class WorldSpec:
    bodies: tuple[DynamicDisk, ...]
    bumpers: tuple[StaticDisk, ...]
    segments: tuple[StaticSegment, ...]
    gravity: tuple[float, float] = (0.0, -GRAVITY_STD)
    air_drag: float = 0.0
    horizon: float = 2.0
    seed: int = 0
    direction: float = 1.0

    @property
    def n_bodies(self) -> int:
        return len(self.bodies)


@dataclass(frozen=True)
class Intervention:
    """Multi-DOF counterfactual intervention on one world element (or identity)."""

    kind: str  # "none" | "bumper_xy" | "segment_pose" | "launch_vel"
    target_id: str = ""
    dx: float = 0.0
    dy: float = 0.0
    dtheta: float = 0.0
    dvx: float = 0.0
    dvy: float = 0.0
    label: str = "base"


@dataclass(frozen=True)
class WorldParams:
    """Per-body and global latent physical parameters for an N-body world."""

    masses: tuple[float, ...]       # length N (body 0 typically fixed to known 1.0 kg)
    restitutions: tuple[float, ...] # length N
    frictions: tuple[float, ...]    # length N
    gravity_scale: float = 1.0
    air_drag: float = 0.0

    def to_vector(self, fix_striker_mass: bool = True) -> np.ndarray:
        """Flatten to 1D vector [g_scale, air_drag, (m_i?, e_i, mu_i)...]."""
        vals = [float(self.gravity_scale), float(self.air_drag)]
        for i in range(len(self.masses)):
            if not (fix_striker_mass and i == 0):
                vals.append(float(self.masses[i]))
            vals.append(float(self.restitutions[i]))
            vals.append(float(self.frictions[i]))
        return np.asarray(vals, dtype=float)

    @classmethod
    def from_vector(
        cls,
        vec: np.ndarray,
        n_bodies: int,
        striker_mass: float = 1.0,
        fix_striker_mass: bool | None = None,
    ) -> WorldParams:
        v = np.asarray(vec, dtype=float)
        if fix_striker_mass is None:
            fix_striker_mass = v.shape != (2 + 3 * n_bodies,)
        if v.shape != (2 + 3 * n_bodies - int(fix_striker_mass),) or not np.isfinite(v).all():
            raise ValueError("Expected one finite vector with the declared number of body parameters")
        g_scale = float(v[0])
        air_drag = float(v[1])
        masses, es, mus = [], [], []
        idx = 2
        for i in range(n_bodies):
            if fix_striker_mass and i == 0:
                masses.append(float(striker_mass))
            else:
                masses.append(float(v[idx]))
                idx += 1
            es.append(float(v[idx]))
            mus.append(float(v[idx + 1]))
            idx += 2
        return cls(
            masses=tuple(masses),
            restitutions=tuple(es),
            frictions=tuple(mus),
            gravity_scale=g_scale,
            air_drag=air_drag,
        )


@dataclass(frozen=True)
class WorldContactEvent:
    row: int
    tick: int
    time_s: float
    body_a: int
    body_b: int            # >= 0 for dynamic body, -1 for static obstacle
    target_kind: str       # "body" | "bumper" | "segment"
    target_id: str
    position: tuple[float, float]
    normal: tuple[float, float]
    incoming_local: tuple[float, float, float]
    outgoing_local: tuple[float, float, float]
    impulse_n: float
    impulse_t: float


def apply_intervention(world: WorldSpec, edit: Intervention) -> WorldSpec:
    """Return a new WorldSpec with the exact counterfactual edit applied."""
    if edit.kind == "none":
        return world

    if edit.kind == "bumper_xy":
        found = False
        new_bumpers = []
        for b in world.bumpers:
            if b.id == edit.target_id:
                found = True
                new_bumpers.append(
                    replace(b, position=(b.position[0] + float(edit.dx), b.position[1] + float(edit.dy)))
                )
            else:
                new_bumpers.append(b)
        if not found:
            raise ValueError(f"Unknown bumper target_id: {edit.target_id}")
        return replace(world, bumpers=tuple(new_bumpers))

    if edit.kind == "segment_pose":
        found = False
        new_segs = []
        c, s = math.cos(float(edit.dtheta)), math.sin(float(edit.dtheta))
        for seg in world.segments:
            if seg.id == edit.target_id:
                found = True
                mx = 0.5 * (seg.a[0] + seg.b[0])
                my = 0.5 * (seg.a[1] + seg.b[1])
                dax, day = seg.a[0] - mx, seg.a[1] - my
                dbx, dby = seg.b[0] - mx, seg.b[1] - my
                a_new = (mx + float(edit.dx) + c * dax - s * day, my + float(edit.dy) + s * dax + c * day)
                b_new = (mx + float(edit.dx) + c * dbx - s * dby, my + float(edit.dy) + s * dbx + c * dby)
                new_segs.append(replace(seg, a=a_new, b=b_new))
            else:
                new_segs.append(seg)
        if not found:
            raise ValueError(f"Unknown segment target_id: {edit.target_id}")
        return replace(world, segments=tuple(new_segs))

    if edit.kind == "launch_vel":
        found = False
        new_bodies = []
        for body in world.bodies:
            if body.id == edit.target_id:
                found = True
                new_bodies.append(
                    replace(
                        body,
                        velocity=(body.velocity[0] + float(edit.dvx), body.velocity[1] + float(edit.dvy)),
                    )
                )
            else:
                new_bodies.append(body)
        if not found:
            raise ValueError(f"Unknown body target_id: {edit.target_id}")
        return replace(world, bodies=tuple(new_bodies))

    raise ValueError(f"Unsupported intervention kind: {edit.kind}")


def apply_world_params(world: WorldSpec, params: WorldParams) -> WorldSpec:
    """Return a new WorldSpec with latent per-body and global physics parameters applied."""
    if any(len(values) != world.n_bodies for values in (params.masses, params.restitutions, params.frictions)):
        raise ValueError(f"Expected {world.n_bodies} body params, got {len(params.masses)}")
    new_bodies = tuple(
        replace(
            b,
            mass=float(params.masses[i]),
            material=BodyMaterial(
                restitution=float(np.clip(params.restitutions[i], 0.0, 1.0)),
                friction=float(np.clip(params.frictions[i], 0.0, 2.0)),
            ),
        )
        for i, b in enumerate(world.bodies)
    )
    gx, gy = world.gravity
    # Scale base gravity magnitude relative to standard GRAVITY_STD
    new_gravity = (gx * params.gravity_scale, gy * params.gravity_scale)
    return replace(world, bodies=new_bodies, gravity=new_gravity, air_drag=float(max(0.0, params.air_drag)))


def simulate_pymunk(
    world: WorldSpec,
    hz: int = 1920,
    *,
    iterations: int = 20,
    record_body_contacts: bool = True,
) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    """Reference Pymunk simulation returning 60 Hz positions (frames+1, N, 2) and first body-body ticks."""
    if hz < 60 or hz % 60:
        raise ValueError("Physics rate hz must be a multiple of 60")

    space = pymunk.Space()
    space.gravity = (float(world.gravity[0]), float(world.gravity[1]))
    space.damping = float(math.exp(-max(0.0, float(world.air_drag))))
    space.iterations = int(iterations)
    space.collision_slop = SLOP
    space.collision_bias = BIAS_BASE ** 60.0

    # Static segments
    for seg in world.segments:
        sh = pymunk.Segment(space.static_body, seg.a, seg.b, float(seg.radius))
        sh.elasticity = float(seg.material.restitution)
        sh.friction = float(seg.material.friction)
        sh.collision_type = 100
        space.add(sh)

    # Static circular bumpers
    for bmp in world.bumpers:
        sh = pymunk.Circle(space.static_body, float(bmp.radius), bmp.position)
        sh.elasticity = float(bmp.material.restitution)
        sh.friction = float(bmp.material.friction)
        sh.collision_type = 101
        space.add(sh)

    # Dynamic disks
    pm_bodies = []
    for idx, d in enumerate(world.bodies):
        moment = pymunk.moment_for_circle(float(d.mass), 0.0, float(d.radius))
        body = pymunk.Body(float(d.mass), moment)
        body.position = d.position
        body.velocity = d.velocity
        body.angular_velocity = float(d.angular_velocity)
        sh = pymunk.Circle(body, float(d.radius))
        sh.elasticity = float(d.material.restitution)
        sh.friction = float(d.material.friction)
        sh.collision_type = idx + 1
        space.add(body, sh)
        pm_bodies.append(body)

    first_pairs: dict[tuple[int, int], int] = {}
    current_tick = [0]

    if record_body_contacts:
        def _on_begin(arbiter, _space, _data):
            a_type, b_type = arbiter.shapes[0].collision_type, arbiter.shapes[1].collision_type
            if 1 <= a_type <= len(pm_bodies) and 1 <= b_type <= len(pm_bodies):
                i, j = sorted((a_type - 1, b_type - 1))
                if (i, j) not in first_pairs:
                    first_pairs[(i, j)] = current_tick[0]
            return True

        for i in range(len(pm_bodies)):
            for j in range(i + 1, len(pm_bodies)):
                space.on_collision(i + 1, j + 1, begin=_on_begin)

    frames = round(world.horizon * 60)
    sub = hz // 60
    dt = 1.0 / hz
    n = len(pm_bodies)
    path = np.empty((frames + 1, n, 2), dtype=float)
    for i, b in enumerate(pm_bodies):
        path[0, i, 0] = b.position.x
        path[0, i, 1] = b.position.y

    tick = 0
    for f in range(frames):
        for _ in range(sub):
            tick += 1
            current_tick[0] = tick
            space.step(dt)
        for i, b in enumerate(pm_bodies):
            path[f + 1, i, 0] = b.position.x
            path[f + 1, i, 1] = b.position.y

    return path, first_pairs


def _seg_dist_sq(px: float, py: float, sx: float, sy: float, abx: float, aby: float, inv_ab2: float) -> float:
    dx = px - sx
    dy = py - sy
    proj = (dx * abx + dy * aby) * inv_ab2
    if proj < 0.0:
        proj = 0.0
    elif proj > 1.0:
        proj = 1.0
    ex = dx - proj * abx
    ey = dy - proj * aby
    return ex * ex + ey * ey


def _body_can_skip_general(
    x: float,
    y: float,
    vx: float,
    vy: float,
    w: float,
    r: float,
    b_mu: float,
    n_ticks: int,
    inv_hz: float,
    dt_m: float,
    gx: float,
    gy: float,
    lam: float,
    lam_n: float,
    s1: float,
    s2: float,
    sagitta_g: float,
    bumpers,
    segments,
    horiz_segments,
):
    """Test whether one dynamic disk can advance n_ticks analytically without hitting any static obstacle."""
    # 1. Exact flat horizontal segment rest / pure roll / pure slide (works for ANY air_drag >= 0!)
    if gx == 0.0 and gy < 0.0 and abs(vy) < 1e-11:
        g_mag = -gy
        is_at_rest = abs(vx) < 1e-11 and abs(w) < 1e-11
        for s_idx, y_seg, left, right, seg_r, seg_mu in horiz_segments:
            dist_min = r + seg_r
            dy = y - y_seg
            if dy >= 0.0 and dy * dy <= dist_min * dist_min + 1e-13:
                depth = dist_min - dy
                if depth <= SLOP - 1e-7 and left + 1e-6 <= x <= right - 1e-6:
                    if is_at_rest:
                        x1 = x
                        vx1 = 0.0
                        w1 = 0.0
                        sag_x = 0.0
                    else:
                        vt = -vx - w * r
                        mu = b_mu * seg_mu
                        abs_vt = abs(vt)
                        if abs_vt < 1e-11:
                            # Pure rolling (exact for both undamped lam == 1 and damped lam < 1!)
                            if lam == 1.0:
                                x1 = x + vx * dt_m
                                vx1 = vx
                                w1 = w
                                sag_x = 0.0
                            else:
                                x1 = x + inv_hz * vx * s1
                                vx1 = lam_n * vx
                                w1 = lam_n * w
                                drag_rate = (1.0 - lam) / inv_hz
                                sag_x = drag_rate * abs(vx) * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)
                        else:
                            # Pure sliding (same-sign slip across all n_ticks)
                            step_slip_total = 3.0 * mu * g_mag * inv_hz * s1
                            if lam_n * abs_vt >= step_slip_total + 1e-9:
                                ax = (mu * g_mag) if vt > 0.0 else (-mu * g_mag)
                                ax_dt = ax * inv_hz
                                if lam == 1.0:
                                    x1 = x + vx * dt_m + ax * (n_ticks * (n_ticks - 1) * 0.5 * inv_hz * inv_hz)
                                    vx1 = vx + ax * dt_m
                                    w1 = w + 2.0 * ax * dt_m / r
                                    sag_x = abs(ax) * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)
                                else:
                                    x1 = x + inv_hz * (vx * s1 + ax_dt * s2)
                                    vx1 = lam_n * vx + ax_dt * s1
                                    w1 = lam_n * w + (2.0 * ax_dt / r) * s1
                                    drag_rate = (1.0 - lam) / inv_hz
                                    v_max = abs(vx) + abs(ax) * dt_m
                                    sag_x = (abs(ax) + drag_rate * v_max) * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)
                            else:
                                break
                    x_lo = (x if x < x1 else x1) - sag_x
                    x_hi = (x1 if x1 > x else x) + sag_x
                    if left + 1e-6 <= x_lo and x_hi <= right - 1e-6:
                        mid_x = 0.5 * (x + x1)
                        rad = 0.5 * abs(x1 - x) + sag_x + 1e-6
                        # Clear of all bumpers
                        ok = True
                        for _bi, bx, by, br, _be, _bmu, _bid in bumpers:
                            dbx = mid_x - bx
                            dby = y - by
                            lim_b = r + br + rad
                            if dbx * dbx + dby * dby <= lim_b * lim_b:
                                ok = False
                                break
                        if not ok:
                            return (0,)
                        # Clear of all OTHER segments
                        for oi, sx, sy, abx, aby, inv_ab2, sr, _se, _smu, _sid in segments:
                            if oi == s_idx:
                                continue
                            lim_s = r + sr + rad
                            if _seg_dist_sq(mid_x, y, sx, sy, abx, aby, inv_ab2) <= lim_s * lim_s:
                                return (0,)
                        return (
                            2,
                            s_idx,
                            x1,
                            y,
                            vx1,
                            0.0,
                            w1,
                            mid_x,
                            y,
                            rad,
                        )

    # 2. Exact damped/undamped ballistic free-flight jump
    if lam == 1.0:
        half_nn1 = n_ticks * (n_ticks - 1) * 0.5 * inv_hz * inv_hz
        x1 = x + vx * dt_m + gx * half_nn1
        y1 = y + vy * dt_m + gy * half_nn1
        vx1 = vx + gx * dt_m
        vy1 = vy + gy * dt_m
        w1 = w
        sag = sagitta_g
    else:
        ax_dt = gx * inv_hz
        ay_dt = gy * inv_hz
        x1 = x + inv_hz * (vx * s1 + ax_dt * s2)
        y1 = y + inv_hz * (vy * s1 + ay_dt * s2)
        vx1 = lam_n * vx + ax_dt * s1
        vy1 = lam_n * vy + ay_dt * s1
        w1 = lam_n * w
        # Conservative bound including drag deceleration curvature
        drag_rate = (1.0 - lam) / inv_hz
        v_max = math.hypot(vx, vy) + math.hypot(gx, gy) * dt_m
        sag = sagitta_g + drag_rate * v_max * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)

    mid_x = 0.5 * (x + x1)
    mid_y = 0.5 * (y + y1)
    rad = 0.5 * math.hypot(x1 - x, y1 - y) + sag + 1e-6

    for _bi, bx, by, br, _be, _bmu, _bid in bumpers:
        dbx = mid_x - bx
        dby = mid_y - by
        lim_b = r + br + rad
        if dbx * dbx + dby * dby <= lim_b * lim_b:
            return (0,)
    for _oi, sx, sy, abx, aby, inv_ab2, sr, _se, _smu, _sid in segments:
        lim_s = r + sr + rad
        if _seg_dist_sq(mid_x, mid_y, sx, sy, abx, aby, inv_ab2) <= lim_s * lim_s:
            return (0,)
    return (1, 0, x1, y1, vx1, vy1, w1, mid_x, mid_y, rad)


def simulate_adaptive(
    world: WorldSpec,
    hz: int = 1920,
    *,
    iterations: int = 20,
    record_events: bool = False,
    row_idx: int = 0,
) -> tuple[np.ndarray, dict[tuple[int, int], int], list[WorldContactEvent]]:
    """Analytic free-flight/support skips with tick-level iterative contact resolution."""
    if hz < 60 or hz % 60:
        raise ValueError("Forecast rate hz must be a multiple of 60")

    n = world.n_bodies
    inv_hz = 1.0 / hz
    gx, gy = float(world.gravity[0]), float(world.gravity[1])
    gx_dt = gx * inv_hz
    gy_dt = gy * inv_hz
    air_drag = max(0.0, float(world.air_drag))
    lam = 1.0 if air_drag == 0.0 else math.exp(-air_drag * inv_hz)
    g_mag = math.hypot(gx, gy)
    bias_coef = 1.0 - BIAS_BASE ** (60.0 / hz)

    # Mutable per-body state lists (fast scalar indexing in Python tight loops)
    xs = [float(b.position[0]) for b in world.bodies]
    ys = [float(b.position[1]) for b in world.bodies]
    vxs = [float(b.velocity[0]) for b in world.bodies]
    vys = [float(b.velocity[1]) for b in world.bodies]
    ws = [float(b.angular_velocity) for b in world.bodies]
    rs = [float(b.radius) for b in world.bodies]
    invs = [1.0 / float(b.mass) for b in world.bodies]
    inv3s = [1.0 / (3.0 * inv) for inv in invs]
    two_inv_rs = [2.0 * inv / r for inv, r in zip(invs, rs)]
    es = [float(b.material.restitution) for b in world.bodies]
    mus = [float(b.material.friction) for b in world.bodies]
    body_ids = [b.id for b in world.bodies]

    # Precompute static bumpers and segments
    bumpers = [
        (
            b_idx,
            float(b.position[0]),
            float(b.position[1]),
            float(b.radius),
            float(b.material.restitution),
            float(b.material.friction),
            b.id,
        )
        for b_idx, b in enumerate(world.bumpers)
    ]
    n_bumpers = len(bumpers)

    segments = []
    horiz_segments = []
    for s_idx, s in enumerate(world.segments):
        sx, sy = float(s.a[0]), float(s.a[1])
        abx, aby = float(s.b[0] - s.a[0]), float(s.b[1] - s.a[1])
        inv_ab2 = 1.0 / max(abx * abx + aby * aby, 1e-18)
        sleft, sright = sorted((float(s.a[0]), float(s.b[0])))
        segments.append(
            (
                s_idx,
                sx,
                sy,
                abx,
                aby,
                inv_ab2,
                float(s.radius),
                float(s.material.restitution),
                float(s.material.friction),
                s.id,
            )
        )
        if abs(s.a[1] - s.b[1]) < 1e-12:
            horiz_segments.append(
                (s_idx, sy, sleft, sright, float(s.radius), float(s.material.friction))
            )
    n_segments = len(segments)

    # Precompute pairwise body constants
    pairs_ij = []
    for i in range(n):
        for j in range(i + 1, n):
            r_sum = rs[i] + rs[j]
            inv_sum = invs[i] + invs[j]
            pair_bit = 1 << (n_bumpers + n_segments + j)
            pairs_ij.append(
                (
                    i,
                    j,
                    r_sum,
                    r_sum * r_sum + 1e-13,
                    es[i] * es[j],
                    mus[i] * mus[j],
                    inv_sum,
                    1.0 / (3.0 * inv_sum),
                    pair_bit,
                )
            )

    # Precompute skip-interval constants for power-of-2 / sub_per_frame divisors
    frames = round(world.horizon * 60)
    sub_per_frame = hz // 60
    skip_cache: dict[int, tuple[float, float, float, float, float]] = {}

    def _get_skip_consts(n_ticks: int):
        val = skip_cache.get(n_ticks)
        if val is None:
            dt_m = n_ticks * inv_hz
            sag_g = g_mag * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)
            if lam == 1.0:
                val = (dt_m, 1.0, float(n_ticks), 0.5 * n_ticks * (n_ticks - 1), sag_g)
            else:
                lam_n = lam ** n_ticks
                # Two geometric sums of the discrete velocity update. Subtracting near-equal
                # powers loses precision twice at low drag. Pay O(n_ticks) once per skip length.
                s1 = s2 = 0.0
                for _ in range(n_ticks):
                    s2 += s1
                    s1 = lam * s1 + 1.0
                val = (dt_m, lam_n, s1, s2, sag_g)
            skip_cache[n_ticks] = val
        return val

    path = np.empty((frames + 1, n, 2), dtype=float)
    for i in range(n):
        path[0, i, 0] = xs[i]
        path[0, i, 1] = ys[i]

    first_pairs: dict[tuple[int, int], int] = {}
    events: list[WorldContactEvent] = []
    prev_masks = [0] * n

    def step_ticks(start_tick: int, count: int):
        for t_off in range(1, count + 1):
            tick = start_tick + t_off
            for i in range(n):
                xs[i] += vxs[i] * inv_hz
                ys[i] += vys[i] * inv_hz

            cons = []
            masks = [0] * n

            # Body vs static bumpers & segments
            for i in range(n):
                xi, yi = xs[i], ys[i]
                vxi, vyi, wi = vxs[i], vys[i], ws[i]
                ri, invi, inv3i = rs[i], invs[i], inv3s[i]
                ei, mui = es[i], mus[i]
                mi = 0

                for b_idx, bx, by, br, be, bmu, bid in bumpers:
                    d_min = ri + br
                    dx = xi - bx
                    dy = yi - by
                    n2 = dx * dx + dy * dy
                    if n2 <= d_min * d_min + 1e-13:
                        dist = math.sqrt(n2)
                        inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                        nx, ny = dx * inv_d, dy * inv_d
                        rev = vxi * nx + vyi * ny
                        ret = -vxi * ny + vyi * nx - wi * ri
                        reb = -rev * (ei * be)
                        bit = 1 << b_idx
                        cons.append(
                            [i, -1, nx, ny, invi, inv3i, reb, mui * bmu, 0.0, 0.0, d_min - dist, bit, "bumper", bid, rev, ret]
                        )
                        mi |= bit

                for s_idx, sx, sy, abx, aby, inv_ab2, sr, se, smu, sid in segments:
                    d_min = ri + sr
                    dx = xi - sx
                    dy = yi - sy
                    proj = (dx * abx + dy * aby) * inv_ab2
                    if proj < 0.0:
                        proj = 0.0
                    elif proj > 1.0:
                        proj = 1.0
                    ex = dx - proj * abx
                    ey = dy - proj * aby
                    n2 = ex * ex + ey * ey
                    if n2 <= d_min * d_min + 1e-13:
                        dist = math.sqrt(n2)
                        inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                        nx, ny = ex * inv_d, ey * inv_d
                        rev = vxi * nx + vyi * ny
                        ret = -vxi * ny + vyi * nx - wi * ri
                        reb = -rev * (ei * se)
                        bit = 1 << (n_bumpers + s_idx)
                        cons.append(
                            [i, -1, nx, ny, invi, inv3i, reb, mui * smu, 0.0, 0.0, d_min - dist, bit, "segment", sid, rev, ret]
                        )
                        mi |= bit
                masks[i] = mi

            # Dynamic body-body pairs
            for i, j, r_sum, r_sum2, e_ij, mu_ij, inv_ij, inv3_ij, pair_bit in pairs_ij:
                dx = xs[i] - xs[j]
                dy = ys[i] - ys[j]
                n2 = dx * dx + dy * dy
                if n2 <= r_sum2:
                    dist = math.sqrt(n2)
                    inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                    nx, ny = dx * inv_d, dy * inv_d
                    rvx = vxs[i] - vxs[j]
                    rvy = vys[i] - vys[j]
                    rev = rvx * nx + rvy * ny
                    ret = -rvx * ny + rvy * nx - (ws[i] * rs[i] + ws[j] * rs[j])
                    reb = -rev * e_ij
                    cons.append(
                        [i, j, nx, ny, inv_ij, inv3_ij, reb, mu_ij, 0.0, 0.0, r_sum - dist, pair_bit, "body", body_ids[j], rev, ret]
                    )
                    masks[i] |= pair_bit
                    if (i, j) not in first_pairs:
                        first_pairs[(i, j)] = tick

            # Damping + gravity velocity integration (matches Pymunk exact order!)
            if lam == 1.0:
                for i in range(n):
                    vxs[i] += gx_dt
                    vys[i] += gy_dt
            else:
                for i in range(n):
                    vxs[i] = vxs[i] * lam + gx_dt
                    vys[i] = vys[i] * lam + gy_dt
                    ws[i] *= lam

            nc = len(cons)
            if nc:
                # 1 iteration is mathematically exact if every constraint touches disjoint bodies
                if nc == 1:
                    n_iters = 1
                else:
                    touched = 0
                    shared = False
                    for c in cons:
                        ba = 1 << c[0]
                        if touched & ba:
                            shared = True
                            break
                        touched |= ba
                        if c[1] >= 0:
                            bb = 1 << c[1]
                            if touched & bb:
                                shared = True
                                break
                            touched |= bb
                    n_iters = iterations if shared else 1

                for _it in range(n_iters):
                    max_delta = 0.0
                    for c in cons:
                        a, b, nx, ny, denom, inv3d, reb, mu, jn, jt = (
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]
                        )
                        tx, ty = -ny, nx
                        if b < 0:
                            vn = vxs[a] * nx + vys[a] * ny
                            vt = vxs[a] * tx + vys[a] * ty - ws[a] * rs[a]
                            normal = jn + (reb - vn) / denom
                            if normal < 0.0:
                                normal = 0.0
                            lim = mu * normal
                            tangent = jt - vt * inv3d
                            if tangent < -lim:
                                tangent = -lim
                            elif tangent > lim:
                                tangent = lim
                            dn = normal - jn
                            dt_i = tangent - jt
                            inva = invs[a]
                            vxs[a] += (dn * nx + dt_i * tx) * inva
                            vys[a] += (dn * ny + dt_i * ty) * inva
                            ws[a] -= dt_i * two_inv_rs[a]
                        else:
                            rvx = vxs[a] - vxs[b]
                            rvy = vys[a] - vys[b]
                            vn = rvx * nx + rvy * ny
                            vt = rvx * tx + rvy * ty - (ws[a] * rs[a] + ws[b] * rs[b])
                            normal = jn + (reb - vn) / denom
                            if normal < 0.0:
                                normal = 0.0
                            lim = mu * normal
                            tangent = jt - vt * inv3d
                            if tangent < -lim:
                                tangent = -lim
                            elif tangent > lim:
                                tangent = lim
                            dn = normal - jn
                            dt_i = tangent - jt
                            ix = dn * nx + dt_i * tx
                            iy = dn * ny + dt_i * ty
                            inva, invb = invs[a], invs[b]
                            vxs[a] += ix * inva
                            vys[a] += iy * inva
                            ws[a] -= dt_i * two_inv_rs[a]
                            vxs[b] -= ix * invb
                            vys[b] -= iy * invb
                            ws[b] -= dt_i * two_inv_rs[b]
                        c[8] = normal
                        c[9] = tangent
                        adn = abs(dn)
                        adt = abs(dt_i)
                        if adn > max_delta:
                            max_delta = adn
                        if adt > max_delta:
                            max_delta = adt
                    if max_delta < 1e-12:
                        break

                # Position bias correction
                for c in cons:
                    pen = c[10] - SLOP
                    if pen > 0.0:
                        scale = pen * bias_coef / c[4]
                        sx_p = scale * c[2]
                        sy_p = scale * c[3]
                        a, b = c[0], c[1]
                        xs[a] += invs[a] * sx_p
                        ys[a] += invs[a] * sy_p
                        if b >= 0:
                            xs[b] -= invs[b] * sx_p
                            ys[b] -= invs[b] * sy_p

                if record_events:
                    for c in cons:
                        a, b, nx, ny = c[0], c[1], c[2], c[3]
                        bit = c[11]
                        if not (prev_masks[a] & bit):
                            tx, ty = -ny, nx
                            if b < 0:
                                vn_out = vxs[a] * nx + vys[a] * ny
                                vt_out = vxs[a] * tx + vys[a] * ty - ws[a] * rs[a]
                            else:
                                rvx = vxs[a] - vxs[b]
                                rvy = vys[a] - vys[b]
                                vn_out = rvx * nx + rvy * ny
                                vt_out = rvx * tx + rvy * ty - (ws[a] * rs[a] + ws[b] * rs[b])
                            w_out_rim = ws[a] * rs[a]
                            w_in_rim = w_out_rim + 2.0 * c[9] * invs[a]
                            events.append(
                                WorldContactEvent(
                                    row=row_idx,
                                    tick=tick,
                                    time_s=tick * inv_hz,
                                    body_a=a,
                                    body_b=b,
                                    target_kind=c[12],
                                    target_id=c[13],
                                    position=(xs[a], ys[a]),
                                    normal=(nx, ny),
                                    incoming_local=(c[14], c[15], w_in_rim),
                                    outgoing_local=(vn_out, vt_out, w_out_rim),
                                    impulse_n=c[8],
                                    impulse_t=c[9],
                                )
                            )

            if record_events:
                for i in range(n):
                    prev_masks[i] = masks[i]

    def advance(start_tick: int, n_ticks: int):
        if n_ticks <= 2:
            step_ticks(start_tick, n_ticks)
            return

        dt_m, lam_n, s1, s2, sag_g = _get_skip_consts(n_ticks)
        skips = []
        all_ok = True
        for i in range(n):
            res = _body_can_skip_general(
                xs[i],
                ys[i],
                vxs[i],
                vys[i],
                ws[i],
                rs[i],
                mus[i],
                n_ticks,
                inv_hz,
                dt_m,
                gx,
                gy,
                lam,
                lam_n,
                s1,
                s2,
                sag_g,
                bumpers,
                segments,
                horiz_segments,
            )
            if not res[0]:
                all_ok = False
                break
            skips.append(res)

        if all_ok:
            # Verify pairwise body-body clearance across the entire n_ticks arc
            for i, j, r_sum, _r2, _e, _m, _iv, _iv3, _pb in pairs_ij:
                ri_skip = skips[i]
                rj_skip = skips[j]
                dx = ri_skip[7] - rj_skip[7]
                dy = ri_skip[8] - rj_skip[8]
                lim = r_sum + ri_skip[9] + rj_skip[9]
                if dx * dx + dy * dy <= lim * lim:
                    all_ok = False
                    break

        if all_ok:
            for i in range(n):
                sk = skips[i]
                xs[i], ys[i], vxs[i], vys[i], ws[i] = sk[2], sk[3], sk[4], sk[5], sk[6]
                if record_events:
                    prev_masks[i] = (1 << (n_bumpers + sk[1])) if sk[0] == 2 else 0
            return

        if n_ticks >= 8 and n_ticks % 4 == 0:
            step = n_ticks // 4
            for p in range(4):
                advance(start_tick + p * step, step)
        elif n_ticks % 2 == 0:
            step = n_ticks // 2
            advance(start_tick, step)
            advance(start_tick + step, step)
        else:
            step_ticks(start_tick, n_ticks)

    for frame in range(frames):
        advance(frame * sub_per_frame, sub_per_frame)
        for i in range(n):
            path[frame + 1, i, 0] = xs[i]
            path[frame + 1, i, 1] = ys[i]

    return path, first_pairs, events


def simulate_adaptive_batch(
    base_world: WorldSpec,
    interventions: list[Intervention],
    params_list: list[WorldParams],
    hz: int = 1920,
    *,
    iterations: int = 20,
    record_events: bool = False,
) -> tuple[np.ndarray, list[dict[tuple[int, int], int]], list[WorldContactEvent]]:
    """Simulate matched lists of (intervention, params) on base_world using the adaptive N-body solver."""
    count = len(interventions)
    if len(params_list) != count:
        raise ValueError("interventions and params_list must have identical length")
    frames = round(base_world.horizon * 60)
    paths = np.empty((count, frames + 1, base_world.n_bodies, 2), dtype=float)
    pairs_out = []
    events_out: list[WorldContactEvent] = []
    # Cache edited base geometry by intervention to avoid redundant dataclass rebuilds
    edit_cache: dict[Intervention, WorldSpec] = {}
    for row in range(count):
        edit = interventions[row]
        w_ed = edit_cache.get(edit)
        if w_ed is None:
            w_ed = apply_intervention(base_world, edit)
            edit_cache[edit] = w_ed
        w_full = apply_world_params(w_ed, params_list[row])
        p, fp, ev = simulate_adaptive(
            w_full,
            hz=hz,
            iterations=iterations,
            record_events=record_events,
            row_idx=row,
        )
        paths[row] = p
        pairs_out.append(fp)
        if record_events:
            events_out.extend(ev)
    return paths, pairs_out, events_out
