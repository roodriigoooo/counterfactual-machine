"""Variable-size Entity-Event Graph Abducer with permutation-invariant multi-drop pooling.

Operates on arbitrary N-body worlds (N >= 2) and arbitrary numbers of observed drops (M >= 1):
- Encodes each body's 60 Hz nominal-vs-observed trajectory residual with a weight-shared 1D ConvNet.
- Connects dynamic disks and static obstacles to nominal and observed contact-event nodes,
  with pooled scene context at a global environment node.
- Runs 3 rounds of Entity <-> Event <-> Global message passing so mass-ratio information propagates
  along multi-stage collision chains (e.g. body_0 -> body_1 -> body_2 -> body_3 -> body_4).
- Pools across M >= 1 observed drops permutation-invariantly, then predicts exact block-Cholesky
  posteriors in logit space: 2D global (gravity_scale, air_drag) + per-body 2D/3D (mass, e, mu).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .world_engine import (
    Intervention,
    WorldSpec,
    apply_intervention,
    apply_world_params,
    simulate_adaptive,
)
from .world_scenarios import prior_bounds_world, prior_midpoint_world

MAX_EVENTS_PER_DROP = 24
SEQ_CHANNELS = 14
ENTITY_FEAT_DIM = 18
EVENT_FEAT_DIM = 20


def params_to_logit_vec(vec: np.ndarray, lo: np.ndarray, hi: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    u = np.clip((vec - lo) / (hi - lo), eps, 1.0 - eps)
    return np.log(u / (1.0 - u))


def logit_vec_to_params(eta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    s = np.exp(-np.logaddexp(0.0, -eta))
    return lo + (hi - lo) * s


def logit_uniform_log_prior_vec(eta: np.ndarray) -> np.ndarray:
    """Exact log-density of a Uniform([lo, hi]) prior transformed to unconstrained logit space."""
    return np.sum(-np.logaddexp(0.0, -eta) - np.logaddexp(0.0, eta), axis=-1)


def block_slices(n_bodies: int, fix_striker_mass: bool = True) -> list[tuple[int, int]]:
    """Index ranges for the global block followed by one block per disk."""
    idx = 4 if fix_striker_mass else 5
    slices = [(0, 2), (2, idx)]
    for _ in range(1, n_bodies):
        slices.append((idx, idx + 3))
        idx += 3
    return slices


def block_cholesky_log_prob(
    etas: np.ndarray,
    block_mus: list[np.ndarray],
    block_trils: list[np.ndarray],
) -> np.ndarray:
    """Exact multivariate Gaussian log-density for a block-diagonal Cholesky distribution in R^D."""
    total = np.zeros(etas.shape[:-1], dtype=float)
    idx = 0
    for mu_b, L_b in zip(block_mus, block_trils):
        d = len(mu_b)
        diff = etas[..., idx : idx + d] - mu_b
        idx += d
        # Solve L_b @ z = diff^T for d in {2, 3}
        if d == 2:
            z0 = diff[..., 0] / L_b[0, 0]
            z1 = (diff[..., 1] - L_b[1, 0] * z0) / L_b[1, 1]
            quad = z0 * z0 + z1 * z1
            log_det = math.log(float(L_b[0, 0])) + math.log(float(L_b[1, 1]))
        elif d == 3:
            z0 = diff[..., 0] / L_b[0, 0]
            z1 = (diff[..., 1] - L_b[1, 0] * z0) / L_b[1, 1]
            z2 = (diff[..., 2] - L_b[2, 0] * z0 - L_b[2, 1] * z1) / L_b[2, 2]
            quad = z0 * z0 + z1 * z1 + z2 * z2
            log_det = math.log(float(L_b[0, 0])) + math.log(float(L_b[1, 1])) + math.log(float(L_b[2, 2]))
        else:
            z = np.linalg.solve(L_b, diff.T).T
            quad = np.sum(z * z, axis=-1)
            log_det = float(np.sum(np.log(np.diag(L_b))))
        total += -0.5 * (d * math.log(2.0 * math.pi) + 2.0 * log_det + quad)
    return total


def sample_block_gaussian(
    rng: np.random.Generator,
    n_samples: int,
    block_mus: list[np.ndarray],
    block_trils: list[np.ndarray],
    *,
    include_mean: bool = True,
    antithetic: bool = True,
    scale_inflate: float = 1.0,
) -> np.ndarray:
    """Draw low-variance samples from a block-Cholesky Gaussian in R^D."""
    dim = sum(len(m) for m in block_mus)
    rows = []
    if include_mean and n_samples >= 1:
        rows.append(np.zeros((1, dim), dtype=float))
        rem = n_samples - 1
    else:
        rem = n_samples

    if antithetic:
        pairs = rem // 2
        if pairs > 0:
            z = rng.normal(size=(pairs, dim))
            rows.append(z)
            rows.append(-z)
        if rem % 2 == 1:
            rows.append(rng.normal(size=(1, dim)))
    elif rem > 0:
        rows.append(rng.normal(size=(rem, dim)))

    z_all = np.vstack(rows) if rows else np.zeros((0, dim), dtype=float)
    out = np.empty_like(z_all)
    idx = 0
    for mu_b, L_b in zip(block_mus, block_trils):
        d = len(mu_b)
        out[:, idx : idx + d] = mu_b[None, :] + (z_all[:, idx : idx + d] @ (L_b * scale_inflate).T)
        idx += d
    return out


def _finite_diff_vel_acc(xy: np.ndarray, dt: float = 1.0 / 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Noise-suppressed 5-point Savitzky-Golay velocity and 7-point quadratic acceleration on (T, N, 2)."""
    t_len = xy.shape[0]
    vel = np.zeros_like(xy)
    # 5-point linear least-squares slope: [-2, -1, 0, 1, 2] / (10 * dt)
    if t_len >= 5:
        vel[2:-2] = (-2.0 * xy[:-4] - xy[1:-3] + xy[3:-1] + 2.0 * xy[4:]) / (10.0 * dt)
        vel[0] = (xy[1] - xy[0]) / dt
        vel[1] = (xy[2] - xy[0]) / (2.0 * dt)
        vel[-2] = (xy[-1] - xy[-3]) / (2.0 * dt)
        vel[-1] = (xy[-1] - xy[-2]) / dt
    else:
        vel[1:-1] = (xy[2:] - xy[:-2]) / (2.0 * dt)
        vel[0] = (xy[1] - xy[0]) / dt
        vel[-1] = (xy[-1] - xy[-2]) / dt

    acc = np.zeros_like(xy)
    # 7-point quadratic Savitzky-Golay 2nd derivative: [5, 0, -3, -4, -3, 0, 5] / (42 * dt^2)
    if t_len >= 7:
        acc[3:-3] = (
            5.0 * xy[:-6]
            - 3.0 * xy[2:-4]
            - 4.0 * xy[3:-3]
            - 3.0 * xy[4:-2]
            + 5.0 * xy[6:]
        ) / (42.0 * dt * dt)
        acc[0:3] = acc[3:4]
        acc[-3:] = acc[-4:-3]
    else:
        acc[1:-1] = (vel[2:] - vel[:-2]) / (2.0 * dt)
    return vel, acc


def _estimate_ballistic_invariants(obs_xy: np.ndarray, obs_vel: np.ndarray, d_sign: float, dt: float = 1.0 / 60.0):
    """Extract high-SNR local free-flight (gravity_scale, air_drag) sufficient statistics per body."""
    t_len, n, _ = obs_xy.shape
    g_ests = np.ones(n, dtype=float)
    drag_ests = np.full(n, 0.25, dtype=float)
    g_conf = np.zeros(n, dtype=float)
    drag_conf = np.zeros(n, dtype=float)

    # Use raw 2-step acceleration magnitude to detect impact frames and isolate smooth free-flight windows
    raw_acc = np.zeros_like(obs_xy)
    raw_acc[1:-1] = (obs_xy[2:] - 2.0 * obs_xy[1:-1] + obs_xy[:-2]) / (dt * dt)
    for i in range(n):
        # Smooth airborne frames: moving appreciably and no huge impulse spike
        spd = np.linalg.norm(obs_vel[:, i, :], axis=-1)
        # In free flight ay ~ -9.81 +/- 2.5 and |ax| < 4.0; impulse spikes have |a| > 22
        smooth = (spd > 0.25) & (np.abs(raw_acc[:, i, 0]) < 14.0) & (raw_acc[:, i, 1] < -2.0) & (raw_acc[:, i, 1] > -22.0)
        # Find longest contiguous run of smooth frames
        best_s, best_e = 0, 0
        cur_s = -1
        for k in range(2, t_len - 2):
            if smooth[k]:
                if cur_s < 0:
                    cur_s = k
                if k - cur_s + 1 > best_e - best_s:
                    best_s, best_e = cur_s, k + 1
            else:
                cur_s = -1
        run_len = best_e - best_s
        if run_len >= 8:
            ts = np.arange(run_len, dtype=float) * dt
            ts_c = ts - ts.mean()
            denom = float(np.sum(ts_c * ts_c))
            if denom > 1e-8:
                # Fit vy(t) -> gravity, and vx(t) -> air drag
                vx_seg = obs_vel[best_s:best_e, i, 0] * d_sign
                vy_seg = obs_vel[best_s:best_e, i, 1]
                # Quadratic fit directly on position y(t) = y0 + vy0*t + 0.5*ay*t^2 for ultra-low-noise gravity!
                y_seg = obs_xy[best_s:best_e, i, 1]
                poly_y = np.polyfit(ts, y_seg, 2)
                ay_fit = 2.0 * float(poly_y[0])
                # Also fit x(t) = x0 + vx0*t + 0.5*ax*t^2 -> drag ~ -ax / mean(vx)
                x_seg = obs_xy[best_s:best_e, i, 0] * d_sign
                poly_x = np.polyfit(ts, x_seg, 2)
                ax_fit = 2.0 * float(poly_x[0])
                mean_vx = float(np.mean(vx_seg))
                if abs(mean_vx) > 0.30:
                    d_est = -ax_fit / mean_vx
                    drag_ests[i] = float(np.clip(d_est, -0.3, 1.2))
                    drag_conf[i] = min(1.0, run_len / 20.0)
                # Correct ay_fit for estimated drag term (-drag * mean_vy)
                mean_vy = float(np.mean(vy_seg))
                g_corr = -(ay_fit + drag_ests[i] * mean_vy) / 9.81
                g_ests[i] = float(np.clip(g_corr, 0.5, 1.6))
                g_conf[i] = min(1.0, run_len / 18.0)

    return g_ests, g_conf, drag_ests, drag_conf


def _static_graph(world):
    """Capsule endpoints (a circle has coincident endpoints) and undirected pose features."""
    shapes = [*world.bumpers, *world.segments]
    a = np.asarray([b.position for b in world.bumpers] + [s.a for s in world.segments]).reshape(-1, 2)
    b = np.asarray([s.position for s in world.bumpers] + [s.b for s in world.segments]).reshape(-1, 2)
    flip = np.array([world.direction, 1.0])
    center = ((a + b) / 2 - world.bodies[0].position) * flip
    delta = (b - a) * flip
    length = np.linalg.norm(delta, axis=1)
    tangent = delta / np.maximum(length[:, None], 1e-12)
    radius = np.array([s.radius for s in shapes])
    features = np.column_stack((
        length == 0, center, length, tangent[:, 0] ** 2, tangent[:, 0] * tangent[:, 1],
        radius, [s.material.restitution for s in shapes], [s.material.friction for s in shapes],
    )).astype(np.float32)
    return features, {s.id: i for i, s in enumerate(shapes)}, a, b, radius


def encode_world_drop(
    base_world: WorldSpec,
    edit: Intervention,
    obs_xy: np.ndarray,
    prior_cfg: dict | None = None,
) -> dict:
    """Encode one observed drop (edit, noisy 60 Hz obs_xy) into a typed Entity-Event graph dict."""
    n = base_world.n_bodies
    d_sign = float(base_world.direction)
    nom_params = prior_midpoint_world(n, prior_cfg)
    w_nom = apply_world_params(apply_intervention(base_world, edit), nom_params)
    nom_xy, _, nom_events = simulate_adaptive(w_nom, hz=1920, record_events=True)

    static_feats, static_ids, start, end, static_radii = _static_graph(w_nom)
    frames = obs_xy.shape[0]
    obs_vel, obs_acc = _finite_diff_vel_acc(obs_xy)
    nom_vel, nom_acc = _finite_diff_vel_acc(nom_xy)

    # Canonical reflection scaling: flip x-axis when direction == -1
    flip = np.array([d_sign, 1.0], dtype=float)[None, None, :]
    init_pos = np.array([b.position for b in w_nom.bodies], dtype=float)[None, :, :]  # (1, N, 2)
    rel_obs = (obs_xy - init_pos) * flip
    vel_obs_c = obs_vel * flip
    res_pos = (obs_xy - nom_xy) * flip
    res_vel = (obs_vel - nom_vel) * flip
    res_acc = np.clip((obs_acc - nom_acc) * flip, -25.0, 25.0) * 0.1

    spd_obs = np.linalg.norm(vel_obs_c, axis=-1, keepdims=True)
    res_p_norm = np.linalg.norm(res_pos, axis=-1, keepdims=True)
    res_v_norm = np.linalg.norm(res_vel, axis=-1, keepdims=True)
    t_norm = np.broadcast_to(np.linspace(0.0, 1.0, frames)[:, None, None], (frames, n, 1))

    # Per-body sequence tensor: (N, T, 14)
    seq_tn = np.concatenate(
        [rel_obs, vel_obs_c, spd_obs, res_pos, res_p_norm, res_vel, res_v_norm, res_acc, t_norm],
        axis=-1,
    )
    seq = np.transpose(seq_tn, (1, 0, 2)).astype(np.float32)

    # Extract deduplicated nominal + observed contact-event nodes
    ev_list = []
    seen_nom: dict[tuple[int, int, str], int] = {}
    # Sort nominal events by impulse magnitude descending within time order to keep salient impacts
    for e in nom_events:
        frame_k = int(round(e.time_s * 60.0))
        frame_k = max(0, min(frames - 1, frame_k))
        key = (e.body_a, e.body_b, e.target_id)
        prev_k = seen_nom.get(key, -999)
        if frame_k - prev_k < 5:
            continue
        seen_nom[key] = frame_k
        imp = math.hypot(e.impulse_n, e.impulse_t)
        if e.target_kind != "body" and imp < 0.015:
            continue
        ev_list.append(
            {
                "obstacle": static_ids.get(e.target_id, -1) if e.body_b < 0 else -1,
                "priority": 10.0 + imp if e.target_kind == "body" else imp,
                "body_a": e.body_a,
                "body_b": e.body_b,
                "frame": frame_k,
                "is_body": 1.0 if e.target_kind == "body" else 0.0,
                "is_bumper": 1.0 if e.target_kind == "bumper" else 0.0,
                "is_segment": 1.0 if e.target_kind == "segment" else 0.0,
                "is_nom": 1.0,
                "is_obs": 0.0,
                "nx": e.normal[0] * d_sign,
                "ny": e.normal[1],
            }
        )

    # Source B: Observed body-body proximity events (captures impacts missed by nominal rollout!)
    radii = [float(b.radius) for b in w_nom.bodies]
    for i in range(n):
        for j in range(i + 1, n):
            diff = obs_xy[:, i, :] - obs_xy[:, j, :]
            dist = np.linalg.norm(diff, axis=-1) - (radii[i] + radii[j])
            min_k = int(np.argmin(dist))
            if dist[min_k] < 0.032:
                # Check if already covered by nominal (i, j) within 6 frames
                already = any(
                    ev["body_a"] == i and ev["body_b"] == j and abs(ev["frame"] - min_k) <= 6
                    for ev in ev_list
                )
                dvec = diff[min_k]
                dn = max(float(np.linalg.norm(dvec)), 1e-6)
                ev_list.append(
                    {
                        "priority": 12.0 if not already else 8.0,
                        "body_a": i,
                        "body_b": j,
                        "frame": min_k,
                        "is_body": 1.0,
                        "is_bumper": 0.0,
                        "is_segment": 0.0,
                        "is_nom": 0.0,
                        "is_obs": 1.0,
                        "nx": float(dvec[0] / dn) * d_sign,
                        "ny": float(dvec[1] / dn),
                    }
                )

    # Source C: Observed velocity-kink events per body (captures static bounces missed by nominal!)
    acc_mag = np.linalg.norm(obs_acc, axis=-1)  # (T, N)
    for i in range(n):
        # Exclude frame 0/1 and last frame
        interior = acc_mag[2:-2, i]
        if len(interior) == 0:
            continue
        # Pick top-2 separated acceleration peaks > 25 m/s^2
        order = np.argsort(interior)[::-1]
        picked_k = []
        for idx_p in order:
            if interior[idx_p] < 25.0:
                break
            k = int(idx_p) + 2
            if any(abs(k - pk) <= 6 for pk in picked_k):
                continue
            # Skip if already near a body-body event involving body i
            if any((ev["body_a"] == i or ev["body_b"] == i) and abs(ev["frame"] - k) <= 4 for ev in ev_list):
                continue
            # Associate a kink only when its surface is within observation resolution.
            obstacle = -1
            if len(start):
                ab = end - start
                proj = ((obs_xy[k, i] - start) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12)
                gaps = np.abs(np.linalg.norm(obs_xy[k, i] - start - np.clip(proj, 0, 1)[:, None] * ab, axis=1)
                              - radii[i] - static_radii)
                nearest = int(np.argmin(gaps))
                if gaps[nearest] < 0.032:
                    obstacle = nearest
            picked_k.append(k)
            dv = obs_vel[min(frames - 1, k + 2), i] - obs_vel[max(0, k - 2), i]
            dvn = max(float(np.linalg.norm(dv)), 1e-6)
            ev_list.append(
                {
                    "obstacle": obstacle,
                    "priority": float(min(interior[idx_p] * 0.05, 6.0)),
                    "body_a": i,
                    "body_b": -1,
                    "frame": k,
                    "is_body": 0.0,
                    "is_bumper": float(0 <= obstacle < len(w_nom.bumpers)),
                    "is_segment": float(obstacle >= len(w_nom.bumpers)),
                    "is_nom": 0.0,
                    "is_obs": 1.0,
                    "nx": float(dv[0] / dvn) * d_sign,
                    "ny": float(dv[1] / dvn),
                }
            )
            if len(picked_k) >= 2:
                break

    # Keep top MAX_EVENTS_PER_DROP events by priority, then sort chronologically
    ev_list.sort(key=lambda e: -e["priority"])
    ev_list = ev_list[:MAX_EVENTS_PER_DROP]
    ev_list.sort(key=lambda e: (e["frame"], e["body_a"], e["body_b"]))

    # Build event tensors
    n_ev = len(ev_list)
    contact_kinematics = np.zeros((max(1, n_ev), 3), dtype=np.float32)
    ev_feats = np.zeros((max(1, n_ev), EVENT_FEAT_DIM), dtype=np.float32)
    ev_body_a = np.zeros((max(1, n_ev),), dtype=np.int64)
    ev_body_b = np.full((max(1, n_ev),), -1, dtype=np.int64)
    ev_spans = np.zeros((max(1, n_ev), 2), dtype=np.int64)
    ev_valid = np.zeros((max(1, n_ev),), dtype=bool)

    n_static_per_body = np.zeros(n, dtype=float)
    n_body_per_body = np.zeros(n, dtype=float)

    for idx_e, ev in enumerate(ev_list):
        a = ev["body_a"]
        b = ev["body_b"]
        k = ev["frame"]
        k0 = max(0, k - 3)
        k1 = min(frames - 1, k + 8)
        k_pre = max(0, k - 2)
        k_post = min(frames - 1, k + 3)

        pre_a = float(np.linalg.norm(obs_vel[k_pre, a]))
        post_a = float(np.linalg.norm(obs_vel[k_post, a]))
        dv_a = float(np.linalg.norm(obs_vel[k_post, a] - obs_vel[k_pre, a]))
        loc_rp_a = float(np.mean(res_p_norm[k0 : k1 + 1, a, 0]))
        loc_rv_a = float(np.mean(res_v_norm[k0 : k1 + 1, a, 0]))

        # Dimensionless physical invariants: restitution proxy & momentum-exchange mass ratio!
        speed_ratio_a = float(np.clip(post_a / max(pre_a, 0.15), 0.0, 2.0))
        nom_pre_a = float(np.linalg.norm(nom_vel[k_pre, a]))
        nom_post_a = float(np.linalg.norm(nom_vel[k_post, a]))
        nom_ratio_a = float(np.clip(nom_post_a / max(nom_pre_a, 0.15), 0.0, 2.0))
        res_ratio_a = speed_ratio_a - nom_ratio_a

        if b >= 0:
            pre_b = float(np.linalg.norm(obs_vel[k_pre, b]))
            post_b = float(np.linalg.norm(obs_vel[k_post, b]))
            dv_b = float(np.linalg.norm(obs_vel[k_post, b] - obs_vel[k_pre, b]))
            # Exact Newtonian momentum-ratio invariant: ||dv_a|| / (||dv_a|| + ||dv_b||) = m_b / (m_a + m_b)!
            mass_ratio_obs = float(dv_a / max(dv_a + dv_b, 0.05))
            nom_dva = float(np.linalg.norm(nom_vel[k_post, a] - nom_vel[k_pre, a]))
            nom_dvb = float(np.linalg.norm(nom_vel[k_post, b] - nom_vel[k_pre, b]))
            mass_ratio_res = mass_ratio_obs - float(nom_dva / max(nom_dva + nom_dvb, 0.05))
            n_body_per_body[a] += 1.0
            n_body_per_body[b] += 1.0
        else:
            pre_b, post_b, dv_b = 0.0, 0.0, 0.0
            mass_ratio_obs, mass_ratio_res = 0.0, 0.0
            n_static_per_body[a] += 1.0

        vrel = obs_vel[k_pre, a] - (obs_vel[k_pre, b] if b >= 0 else 0.0)
        vx, vy = vrel[0] * d_sign, vrel[1]
        nx, ny = ev["nx"], ev["ny"]
        post_spike = res_v_norm[k : k1 + 1, a].max()
        if b >= 0:
            post_spike = max(post_spike, res_v_norm[k : k1 + 1, b].max())
        contact_kinematics[idx_e] = (nx * vx + ny * vy, -ny * vx + nx * vy, post_spike)
        ev_feats[idx_e] = np.array(
            [
                ev["is_body"],
                ev["is_bumper"],
                ev["is_segment"],
                ev["is_nom"],
                ev["is_obs"],
                k / float(frames - 1),
                ev["nx"],
                ev["ny"],
                pre_a,
                post_a,
                dv_a,
                pre_b,
                post_b,
                dv_b,
                loc_rp_a,
                loc_rv_a,
                speed_ratio_a,
                res_ratio_a,
                mass_ratio_obs,
                mass_ratio_res,
            ],
            dtype=np.float32,
        )
        ev_body_a[idx_e] = a
        ev_body_b[idx_e] = b
        ev_spans[idx_e] = (k0, k1)
        ev_valid[idx_e] = True

    # Build per-entity static + ballistic-invariant summary features (N, 18)
    g_ests, g_conf, drag_ests, drag_conf = _estimate_ballistic_invariants(obs_xy, obs_vel, d_sign)
    entity_feats = np.zeros((n, ENTITY_FEAT_DIM), dtype=np.float32)
    for i, body in enumerate(w_nom.bodies):
        disp_obs = np.linalg.norm(obs_xy[:, i, :] - np.array(body.position)[None, :], axis=-1)
        disp_nom = np.linalg.norm(nom_xy[:, i, :] - np.array(body.position)[None, :], axis=-1)
        moved_obs = float(np.max(disp_obs))
        moved_nom = float(np.max(disp_nom))
        max_rp = float(np.max(res_p_norm[:, i, 0]))
        mean_rp = float(np.mean(res_p_norm[:, i, 0]))
        max_rv = float(np.max(res_v_norm[:, i, 0]))
        has_motion = 1.0 if moved_obs > 0.025 else 0.0
        # Fraction of frames with significant speed (identifiability indicator!)
        frac_moving = float(np.mean(spd_obs[:, i, 0] > 0.12))
        entity_feats[i] = np.array(
            [
                float(body.radius) * 10.0,
                1.0 if i == 0 else 0.0,
                float(i == 0 and (prior_cfg or {}).get("striker_mass", 1.0) is not None),
                float(body.velocity[0]) * d_sign,
                float(body.velocity[1]),
                moved_obs,
                moved_nom,
                max_rp,
                mean_rp,
                max_rv,
                has_motion,
                frac_moving,
                math.log1p(n_static_per_body[i]),
                math.log1p(n_body_per_body[i]),
                g_ests[i] - 1.0,
                g_conf[i],
                drag_ests[i] - 0.25,
                drag_conf[i],
            ],
            dtype=np.float32,
        )

    roles = ["bumper"] * len(w_nom.bumpers) + [s.role for s in w_nom.segments]
    return {
        "contact_kinematics": contact_kinematics,
        "static_roles": np.equal.outer(np.asarray(roles, dtype=str), ["support", "wall", "deflector"]).astype(np.float32),
        "static_feats": static_feats,
        "ev_obstacle": np.array([ev.get("obstacle", -1) for ev in ev_list] or [-1]),
        "n_bodies": n,
        "seq": seq,                  # (N, 121, 14)
        "entity_feats": entity_feats, # (N, 14)
        "ev_feats": ev_feats,        # (K, 16)
        "ev_body_a": ev_body_a,      # (K,)
        "ev_body_b": ev_body_b,      # (K,)
        "ev_spans": ev_spans,        # (K, 2)
        "ev_valid": ev_valid,        # (K,)
    }


def _build_cholesky_2x2(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert (..., 5) raw outputs -> (mu (..., 2), tril (..., 2, 2))."""
    mu = raw[..., :2].clamp(-5.0, 5.0)
    diag = torch.nn.functional.softplus(raw[..., 2:4]) + 0.08
    off = raw[..., 4].clamp(-2.5, 2.5)
    tril = torch.zeros((*raw.shape[:-1], 2, 2), dtype=raw.dtype, device=raw.device)
    tril[..., 0, 0] = diag[..., 0]
    tril[..., 1, 1] = diag[..., 1]
    tril[..., 1, 0] = off
    return mu, tril


def _build_cholesky_3x3(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert (..., 9) raw outputs -> (mu (..., 3), tril (..., 3, 3))."""
    mu = raw[..., :3].clamp(-5.0, 5.0)
    diag = torch.nn.functional.softplus(raw[..., 3:6]) + 0.08
    off = raw[..., 6:9].clamp(-2.5, 2.5)
    tril = torch.zeros((*raw.shape[:-1], 3, 3), dtype=raw.dtype, device=raw.device)
    tril[..., 0, 0] = diag[..., 0]
    tril[..., 1, 1] = diag[..., 1]
    tril[..., 2, 2] = diag[..., 2]
    tril[..., 1, 0] = off[..., 0]
    tril[..., 2, 0] = off[..., 1]
    tril[..., 2, 1] = off[..., 2]
    return mu, tril


def _gaussian_nll(eta_true: torch.Tensor, mu: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
    """Exact multivariate Gaussian NLL for batched (..., D) targets and (..., D, D) Cholesky factors."""
    d = eta_true.shape[-1]
    diff = (eta_true - mu).unsqueeze(-1)
    z = torch.linalg.solve_triangular(tril, diff, upper=False).squeeze(-1)
    log_det = torch.diagonal(tril, dim1=-2, dim2=-1).log().sum(dim=-1)
    return 0.5 * (d * math.log(2.0 * math.pi) + 2.0 * log_det + (z * z).sum(dim=-1))


class EntityEventGraphAbducer(nn.Module):
    """Variable-size Entity-Event Graph Neural Network with multi-drop permutation-invariant pooling.

    Weight-shared across dynamic entities, contact events, and observed drops so a single model
    trained on N in {2, 3} operates zero-shot on arbitrary N >= 2 and M >= 1 drops.
    """

    def __init__(self, hidden: int = 64, mp_rounds: int = 3, *, static_nodes: bool = True, contact_features: bool = False):
        super().__init__()
        # Frozen V2 models predate explicit obstacle roles and relative impact velocities.
        self.contact_features = contact_features
        extra = 3 if contact_features else 0
        self.static_in = nn.Sequential(nn.Linear(9 + extra, hidden), nn.LayerNorm(hidden), nn.SiLU()) if static_nodes else None
        self.hidden = hidden
        self.mp_rounds = mp_rounds

        # Shared 1D temporal ConvNet for per-body trajectory residuals
        self.seq_conv = nn.Sequential(
            nn.Conv1d(SEQ_CHANNELS, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        # Initial projections for Entities, Events, and Global node
        self.entity_in = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM + hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.event_in = nn.Sequential(
            nn.Linear(EVENT_FEAT_DIM + extra + hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.glob_init = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Typed Entity <-> Event <-> Global message-passing layers
        self.ev_update = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden * 4, hidden), nn.LayerNorm(hidden), nn.SiLU())
                for _ in range(mp_rounds)
            ]
        )
        self.ev_to_ent_a = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(mp_rounds)])
        self.ev_to_ent_b = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(mp_rounds)])
        self.ent_update = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.SiLU())
                for _ in range(mp_rounds)
            ]
        )
        self.glob_attn = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(mp_rounds)])
        self.glob_update = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden * 3, hidden), nn.LayerNorm(hidden), nn.SiLU())
                for _ in range(mp_rounds)
            ]
        )

        # Permutation-invariant Multi-Drop Set Pooling (Phase 3A built right in!)
        self.drop_ent_attn = nn.Linear(hidden, 1)
        self.drop_ent_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.drop_glob_attn = nn.Linear(hidden, 1)
        self.drop_glob_fuse = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Structured Block-Cholesky Readout Heads (independent of N!)
        # 1. Global environment head -> 2D (gravity_scale, air_drag): 5 params
        self.glob_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 5),
        )
        # 2. Striker body_0 head (known mass) -> 2D (e_0, mu_0): 5 params
        self.striker_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 5),
        )
        # 3. Target entity head (shared across all bodies i >= 1!) -> 3D (mass_i, e_i, mu_i): 9 params
        self.body_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 9),
        )

    @classmethod
    def from_config(cls, cfg):
        return cls(int(cfg.get("hidden", 64)), int(cfg.get("mp_rounds", 3)),
                   contact_features=cfg.get("contact_features", False))

    def encode_single_drop(self, drop: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one drop graph -> (h_ent [N, H], h_glob [H])."""
        seq = torch.as_tensor(drop["seq"], dtype=torch.float32, device=device)  # (N, T, C)
        ent_f = torch.as_tensor(drop["entity_feats"], dtype=torch.float32, device=device)  # (N, 14)
        ev_f = torch.as_tensor(drop["ev_feats"], dtype=torch.float32, device=device)  # (K, 16)
        if self.contact_features:
            ev_f = torch.cat([ev_f, torch.as_tensor(drop["contact_kinematics"], device=device)], dim=1)
        ev_a = torch.as_tensor(drop["ev_body_a"], dtype=torch.long, device=device)  # (K,)
        ev_b = torch.as_tensor(drop["ev_body_b"], dtype=torch.long, device=device)  # (K,)
        ev_spans = torch.as_tensor(drop["ev_spans"], dtype=torch.long, device=device)  # (K, 2)
        ev_valid = torch.as_tensor(drop["ev_valid"], dtype=torch.bool, device=device)  # (K,)

        n, t_len, _ = seq.shape

        # 1. Shared temporal residual encoder per body
        h_seq = self.seq_conv(seq.transpose(1, 2)).transpose(1, 2)  # (N, T, H)
        seq_mean = h_seq.mean(dim=1)
        seq_max = h_seq.max(dim=1).values
        h_ent = self.entity_in(torch.cat([ent_f, seq_mean, seq_max], dim=-1))  # (N, H)

        # 2. Pool temporal features around each event span for body_a and (if body-body) body_b
        t_idx = torch.arange(t_len, device=device)[None, :]  # (1, T)
        in_span = ((t_idx >= ev_spans[:, 0:1]) & (t_idx <= ev_spans[:, 1:2])).to(torch.float32)  # (K, T)
        span_w = in_span / in_span.sum(dim=-1, keepdim=True).clamp_min(1.0)

        h_seq_a = h_seq[ev_a]  # (K, T, H)
        pool_a = (h_seq_a * span_w[..., None]).sum(dim=1)  # (K, H)

        has_b = ev_b >= 0
        ev_b_safe = ev_b.clamp_min(0)
        h_seq_b = h_seq[ev_b_safe]  # (K, T, H)
        pool_b = (h_seq_b * span_w[..., None]).sum(dim=1) * has_b.to(torch.float32)[..., None]

        ev_mask = ev_valid.to(torch.float32)[..., None]  # (K, 1)
        h_ev = self.event_in(torch.cat([ev_f, pool_a, pool_b], dim=-1)) * ev_mask  # (K, H)

        # 3. Global node init
        h_glob = self.glob_init(torch.cat([h_ent.mean(dim=0), h_ent.max(dim=0).values], dim=-1))  # (H,)

        if self.static_in is not None and len(drop["static_feats"]):
            static_f = torch.as_tensor(drop["static_feats"], device=device)
            if self.contact_features:
                static_f = torch.cat([static_f, torch.as_tensor(drop["static_roles"], device=device)], dim=1)
            static_h = self.static_in(static_f)
            obstacle = torch.as_tensor(drop["ev_obstacle"], device=device)
            h_ev = h_ev + static_h[obstacle.clamp_min(0)] * (obstacle >= 0)[:, None]
            h_glob = h_glob + static_h.mean(dim=0)

        # 4. Typed Entity <-> Event <-> Global message passing
        has_b_f = has_b.to(torch.float32)[..., None]
        for r in range(self.mp_rounds):
            # Entity -> Event update
            ha = h_ent[ev_a]  # (K, H)
            hb = h_ent[ev_b_safe] * has_b_f  # (K, H)
            h_ev = (h_ev + self.ev_update[r](torch.cat([h_ev, ha, hb, ha - hb], dim=-1))) * ev_mask

            # Event -> Entity aggregation (both body_a and body_b receive messages!)
            msg_a = self.ev_to_ent_a[r](h_ev) * ev_mask  # (K, H)
            msg_b = self.ev_to_ent_b[r](h_ev) * (ev_mask * has_b_f)  # (K, H)

            agg = torch.zeros_like(h_ent)
            cnt = torch.zeros((n, 1), dtype=torch.float32, device=device)
            agg.index_add_(0, ev_a, msg_a)
            cnt.index_add_(0, ev_a, ev_mask)
            if bool(has_b.any()):
                agg.index_add_(0, ev_b_safe, msg_b)
                cnt.index_add_(0, ev_b_safe, ev_mask * has_b_f)
            # Smooth degree normalization: 0 events -> 0 message; multiple events -> normalized sum
            agg = agg / cnt.clamp_min(1.0).sqrt()

            # Update entities with local event messages + global broadcast
            g_bcast = h_glob[None, :].expand(n, -1)
            h_ent = h_ent + self.ent_update[r](torch.cat([h_ent, agg, g_bcast], dim=-1))

            # Entity + Event -> Global update
            e_logits = self.glob_attn[r](h_ent).squeeze(-1)  # (N,)
            e_w = torch.softmax(e_logits, dim=0)[..., None]
            ent_pool = (h_ent * e_w).sum(dim=0)
            ev_denom = ev_mask.sum().clamp_min(1.0)
            ev_pool = h_ev.sum(dim=0) / ev_denom
            h_glob = h_glob + self.glob_update[r](torch.cat([h_glob, ent_pool, ev_pool], dim=-1))

        return h_ent, h_glob

    def forward_world_drops(
        self,
        drops: list[dict],
        device: torch.device | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode M >= 1 observed drops for one N-body world -> block (mus, trils).

        Returns:
            block_mus:   [mu_glob(2), mu_b0(2), mu_b1(3), ..., mu_b{N-1}(3)]
            block_trils: [L_glob(2,2), L_b0(2,2), L_b1(3,3), ..., L_b{N-1}(3,3)]
        """
        if device is None:
            device = next(self.parameters()).device
        ent_list = []
        glob_list = []
        for drop in drops:
            he, hg = self.encode_single_drop(drop, device)
            ent_list.append(he)
            glob_list.append(hg)

        # Stack across M drops: ent (M, N, H), glob (M, H)
        ent_stack = torch.stack(ent_list, dim=0)
        glob_stack = torch.stack(glob_list, dim=0)

        # Permutation-invariant multi-drop pooling (attention + max + mean)
        ent_att_w = torch.softmax(self.drop_ent_attn(ent_stack).squeeze(-1), dim=0)[..., None]  # (M, N, 1)
        z_ent = self.drop_ent_fuse(
            torch.cat(
                [
                    (ent_stack * ent_att_w).sum(dim=0),
                    ent_stack.max(dim=0).values,
                    ent_stack.mean(dim=0),
                ],
                dim=-1,
            )
        )  # (N, H)

        glob_att_w = torch.softmax(self.drop_glob_attn(glob_stack).squeeze(-1), dim=0)[..., None]  # (M, 1)
        z_glob = self.drop_glob_fuse(
            torch.cat(
                [
                    (glob_stack * glob_att_w).sum(dim=0),
                    glob_stack.max(dim=0).values,
                    glob_stack.mean(dim=0),
                ],
                dim=-1,
            )
        )  # (H,)

        n = z_ent.shape[0]
        g_exp = z_glob[None, :].expand(n, -1)
        ent_with_g = torch.cat([z_ent, g_exp], dim=-1)  # (N, 2H)

        # Readout blocks
        mu_g, L_g = _build_cholesky_2x2(self.glob_head(z_glob))
        block_mus, block_trils = [mu_g], [L_g]
        # Feature 2 marks the externally known mass. Without an anchor all disks
        # share the same three-parameter head, including the launched disk.
        first_unknown = int(drops[0]["entity_feats"][0, 2])
        if first_unknown:
            mu_0, L_0 = _build_cholesky_2x2(self.striker_head(ent_with_g[0]))
            block_mus.append(mu_0)
            block_trils.append(L_0)
        mu, L = _build_cholesky_3x3(self.body_head(ent_with_g[first_unknown:]))
        block_mus.extend(mu.unbind())
        block_trils.extend(L.unbind())

        return block_mus, block_trils


def world_block_nll_loss(
    eta_true: torch.Tensor,
    block_mus: list[torch.Tensor],
    block_trils: list[torch.Tensor],
) -> torch.Tensor:
    """Normalized block-Cholesky NLL loss (global + mean over N bodies), invariant to N."""
    targets = eta_true.split([mu.numel() for mu in block_mus])
    losses = [_gaussian_nll(y, mu, L) for y, mu, L in zip(targets, block_mus, block_trils, strict=True)]
    return losses[0] + torch.stack(losses[1:]).mean()


def predict_world_posterior(
    model: EntityEventGraphAbducer,
    drops: list[dict],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run inference for M >= 1 observed drops -> numpy lists (block_mus, block_trils)."""
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        b_mus, b_trils = model.forward_world_drops(drops, device=device)
    return (
        [m.detach().cpu().numpy().astype(float) for m in b_mus],
        [L.detach().cpu().numpy().astype(float) for L in b_trils],
    )


def train_entity_abducer(
    train_records: list[dict],
    val_records: list[dict],
    cfg: dict,
    seed: int,
    prior_cfg: dict | None = None,
) -> tuple[EntityEventGraphAbducer, float, list[float]]:
    """Train one EntityEventGraphAbducer seed strictly on N in {2, 3} with mixed M=1 & M=2 drops.

    Each record contains:
      - "n_bodies": int
      - "drops": list[dict] (drop 0 is u=0; drop 1.. are extra drops for multi-drop training!)
      - "true_vec": np.ndarray (3*N + 1)
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")

    model = EntityEventGraphAbducer.from_config(cfg).to(device)

    # Precompute target logit vectors per record
    def _prep_targets(recs):
        out = []
        for r in recs:
            lo, hi = prior_bounds_world(r["n_bodies"], prior_cfg)
            eta = params_to_logit_vec(r["true_vec"], lo, hi)
            out.append(torch.as_tensor(eta, dtype=torch.float32, device=device))
        return out

    y_tr = _prep_targets(train_records)
    y_val = _prep_targets(val_records)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 2.5e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg.get("epochs", 45))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    batch_size = int(cfg.get("batch_size", 16))
    multi_drop_prob = float(cfg.get("multi_drop_train_prob", 0.50))

    best_val = float("inf")
    best_state = None
    val_history: list[float] = []
    n_tr = len(train_records)

    for _epoch in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            batch_idx = perm[start : start + batch_size]
            opt.zero_grad()
            losses = []
            for idx in batch_idx:
                rec = train_records[int(idx)]
                avail = rec["drops"]
                # Mix M=1 (passive) and M=2 (active-probe conditioning!) during training
                if len(avail) >= 2 and rng.random() < multi_drop_prob:
                    # Drop 0 + one random extra drop (in random order for permutation invariance!)
                    extra = int(rng.integers(1, len(avail)))
                    chosen = [avail[0], avail[extra]]
                    if rng.random() < 0.5:
                        chosen = chosen[::-1]
                else:
                    chosen = [avail[0]]
                b_mus, b_trils = model.forward_world_drops(chosen, device=device)
                losses.append(world_block_nll_loss(y_tr[int(idx)], b_mus, b_trils))
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Evaluate on validation set (both M=1 and M=2 average for clean checkpointing)
        model.eval()
        with torch.no_grad():
            v_losses = []
            for idx, rec in enumerate(val_records):
                b1_m, b1_L = model.forward_world_drops([rec["drops"][0]], device=device)
                l1 = world_block_nll_loss(y_val[idx], b1_m, b1_L)
                if len(rec["drops"]) >= 2:
                    b2_m, b2_L = model.forward_world_drops([rec["drops"][0], rec["drops"][1]], device=device)
                    l2 = world_block_nll_loss(y_val[idx], b2_m, b2_L)
                    v_losses.append(0.5 * (l1 + l2))
                else:
                    v_losses.append(l1)
            v_loss = float(torch.stack(v_losses).mean())
        val_history.append(v_loss)
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val, val_history
