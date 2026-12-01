"""Partially observed relay worlds with hidden (mass, restitution, friction) and event-residual graph encoding."""

from dataclasses import replace

import numpy as np

from .relay_adaptive import adaptive_forecast
from .relay_forecast import layout
from .relay_world import release

PARAM_NAMES = ("mass", "e_scale", "mu_scale")
MAX_NODES = 10  # 1 global + 4 fixed temporal windows + up to 5 key contact-event nodes
TARGET_TYPES = ("global", "window", "bumper", "floor", "shelf", "pair")


def prior_bounds(cfg):
    b = cfg["param_bounds"]
    lo = np.array([b[k][0] for k in PARAM_NAMES], dtype=float)
    hi = np.array([b[k][1] for k in PARAM_NAMES], dtype=float)
    return lo, hi


def prior_midpoint(cfg):
    lo, hi = prior_bounds(cfg)
    return 0.5 * (lo + hi)


def sample_true_params(parent_seed, cfg):
    """Deterministic hidden physical parameters drawn independently from the layout geometry."""
    rng = np.random.default_rng(parent_seed + 900000)
    lo, hi = prior_bounds(cfg)
    return rng.uniform(lo, hi)


def apply_world_params(base_world, params):
    """Return an immutable copy of base_world with hidden (mass, e_scale, mu_scale) applied."""
    mass, e_scale, mu_scale = (float(params[0]), float(params[1]), float(params[2]))
    b0 = base_world.scene.ball
    b1 = base_world.receiver
    m0 = b0.material.model_copy(
        update={
            "restitution": float(np.clip(b0.material.restitution * e_scale, 0.0, 1.0)),
            "friction": float(np.clip(b0.material.friction * mu_scale, 0.0, 1.0)),
        }
    )
    m1 = b1.material.model_copy(
        update={
            "restitution": float(np.clip(b1.material.restitution * e_scale, 0.0, 1.0)),
            "friction": float(np.clip(b1.material.friction * mu_scale, 0.0, 1.0)),
        }
    )
    return replace(
        base_world,
        receiver=b1.model_copy(update={"mass": mass, "material": m1}),
        scene=base_world.scene.model_copy(update={"ball": b0.model_copy(update={"material": m0})}),
    )


def observe_original_drop(base_world, true_params, parent_seed, cfg):
    """Run ground-truth 1920 Hz Pymunk at u=0 and return noisy 60 Hz positions + identifiability flag."""
    true_world = apply_world_params(base_world, true_params)
    xy_full, events, travel = release(true_world, 0.0, 1920)
    xy_clean = xy_full[::32]  # (121, 2, 2)
    rng = np.random.default_rng(parent_seed + 1900000)
    obs_xy = xy_clean + rng.normal(0.0, cfg["sigma_obs_m"], size=xy_clean.shape)
    receiver_touched = "transfer" in events
    return {
        "obs_xy": obs_xy,
        "clean_xy": xy_clean,
        "true_travel_u0": float(travel),
        "receiver_touched_u0": bool(receiver_touched),
    }


def _canonical_xy(xy, direction, x_origin):
    """Map world (x, y) into reflection-invariant canonical frame centered at striker launch x."""
    out = xy.copy()
    out[..., 0] = direction * (out[..., 0] - x_origin)
    return out


def encode_abduction_graph(base_world, obs_xy, cfg):
    """Build reflection-invariant (sequence, node_features, edge_index, node_mask) from u=0 observation.

    Uses ONE nominal adaptive_1920 rollout at the prior midpoint (zero hidden parameters, zero future edits).
    """
    mid = prior_midpoint(cfg)
    nom_path, nom_pair, _, _, nom_events = adaptive_forecast(
        base_world,
        [0.0],
        [mid[0]],
        1920,
        restitution_scale=[mid[1]],
        friction_scale=[mid[2]],
        record_events=True,
    )
    nom_xy = nom_path[0]  # (121, 2, 2)
    direction = float(base_world.direction)
    x0 = float(base_world.scene.ball.position[0])

    obs_c = _canonical_xy(obs_xy, direction, x0)
    nom_c = _canonical_xy(nom_xy, direction, x0)
    diff_c = obs_c - nom_c  # (121, 2, 2)

    # Finite-difference velocities (m/s) scaled by 0.2 for clean conditioning
    dt = 1.0 / 60.0
    obs_v = np.zeros_like(obs_c)
    nom_v = np.zeros_like(nom_c)
    obs_v[1:] = (obs_c[1:] - obs_c[:-1]) / dt
    nom_v[1:] = (nom_c[1:] - nom_c[:-1]) / dt
    diff_v = obs_v - nom_v

    # Per-frame reflection-invariant sequence: (121, 16)
    seq = np.concatenate(
        [
            obs_c[:, 0],          # 2: striker obs pos
            obs_c[:, 1],          # 2: receiver obs pos
            diff_c[:, 0] * 5.0,   # 2: striker pos residual (scaled)
            diff_c[:, 1] * 5.0,   # 2: receiver pos residual (scaled)
            obs_v[:, 0] * 0.2,    # 2: striker obs vel
            obs_v[:, 1] * 0.2,    # 2: receiver obs vel
            diff_v[:, 0] * 0.2,   # 2: striker vel residual
            diff_v[:, 1] * 0.2,   # 2: receiver vel residual
        ],
        axis=-1,
    )

    # Static geometry summary in canonical frame
    b = base_world.scene.ball
    bump = base_world.scene.bumper
    recv = base_world.receiver
    shelf_y = next((s.a[1] for s in base_world.scene.segments if s.id == "shelf"), 0.0)
    geom = np.array(
        [
            direction * (bump.position[0] - x0),
            bump.position[1],
            bump.radius,
            b.position[1],
            direction * (recv.position[0] - x0),
            recv.position[1],
            recv.radius,
            shelf_y,
        ],
        dtype=float,
    )

    # Build event-segment nodes:
    # Node 0: global summary
    # Nodes 1..4: 4 fixed temporal windows [0..30], [30..60], [60..90], [90..120]
    # Nodes 5..9: up to 5 first/key nominal contact events (bumper, floor, shelf, pair, late shelf/pair)
    node_feats = np.zeros((MAX_NODES, 26), dtype=float)
    node_spans = np.zeros((MAX_NODES, 2), dtype=int)  # [start_frame, end_frame] inclusive
    node_mask = np.zeros(MAX_NODES, dtype=bool)

    def summarize_span(k0, k1, type_name, t_norm, nx=0.0, ny=0.0, edge_m=0.0):
        k0 = max(0, min(120, int(k0)))
        k1 = max(k0, min(120, int(k1)))
        one_hot = np.zeros(len(TARGET_TYPES), dtype=float)
        one_hot[TARGET_TYPES.index(type_name)] = 1.0
        ds = diff_c[k0 : k1 + 1, 0]
        dr = diff_c[k0 : k1 + 1, 1]
        dvs = diff_v[k0 : k1 + 1, 0]
        dvr = diff_v[k0 : k1 + 1, 1]
        obs_r_disp = float(np.max(obs_c[k0 : k1 + 1, 1, 0] - obs_c[0, 1, 0]))
        nom_r_disp = float(np.max(nom_c[k0 : k1 + 1, 1, 0] - nom_c[0, 1, 0]))
        obs_r_speed = float(np.max(np.linalg.norm(obs_v[k0 : k1 + 1, 1], axis=-1)))
        # Receiver movement signal (key identifiability cue for mass!)
        r_moved = float(obs_r_disp > 0.025 or obs_r_speed > 0.25)
        vec = np.concatenate(
            [
                one_hot,  # 6
                [
                    t_norm,
                    nx,
                    ny,
                    edge_m,
                    float(ds.mean(0)[0]) * 5.0,
                    float(ds.mean(0)[1]) * 5.0,
                    float(np.linalg.norm(ds, axis=-1).max()) * 5.0,
                    float(dr.mean(0)[0]) * 5.0,
                    float(dr.mean(0)[1]) * 5.0,
                    float(np.linalg.norm(dr, axis=-1).max()) * 5.0,
                    float(dvs.mean(0)[0]) * 0.2,
                    float(dvs.mean(0)[1]) * 0.2,
                    float(dvr.mean(0)[0]) * 0.2,
                    float(dvr.mean(0)[1]) * 0.2,
                    obs_r_disp,
                    nom_r_disp,
                    (obs_r_disp - nom_r_disp) * 2.0,
                    obs_r_speed * 0.2,
                    r_moved,
                    float(nom_pair[0] >= 0),
                ],  # 20
            ]
        )
        return vec

    # Global node
    node_feats[0] = summarize_span(0, 120, "global", 0.5)
    node_spans[0] = [0, 120]
    node_mask[0] = True

    # 4 temporal anchor windows
    for w_i, (k0, k1) in enumerate([(0, 30), (30, 60), (60, 90), (90, 120)], 1):
        node_feats[w_i] = summarize_span(k0, k1, "window", 0.5 * (k0 + k1) / 120.0)
        node_spans[w_i] = [k0, k1]
        node_mask[w_i] = True

    # Select up to 5 distinct key striker/pair nominal contact events (ordered by time)
    key_events = []
    seen_targets = set()
    for ev in nom_events:
        if ev.body_a != 0:
            continue
        if ev.target not in seen_targets or (ev.target == "shelf" and len(key_events) < 4):
            key_events.append(ev)
            seen_targets.add(ev.target)
            if len(key_events) == 5:
                break

    for e_i, ev in enumerate(key_events, 5):
        center_f = int(round(ev.time_s * 60.0))
        k0, k1 = max(0, center_f - 4), min(120, center_f + 12)
        node_feats[e_i] = summarize_span(
            k0,
            k1,
            ev.target if ev.target in TARGET_TYPES else "window",
            ev.time_s / 2.0,
            nx=direction * ev.normal[0],
            ny=ev.normal[1],
            edge_m=ev.edge_margin_m,
        )
        node_spans[e_i] = [k0, k1]
        node_mask[e_i] = True

    # Adjacency matrix over active nodes (global connected to all; temporal chain; event chain;
    # event connected to overlapping temporal window)
    adj = np.eye(MAX_NODES, dtype=float)
    for i in range(1, MAX_NODES):
        if node_mask[i]:
            adj[0, i] = adj[i, 0] = 1.0
    for i in range(1, 4):
        adj[i, i + 1] = adj[i + 1, i] = 1.0
    for i in range(5, MAX_NODES - 1):
        if node_mask[i] and node_mask[i + 1]:
            adj[i, i + 1] = adj[i + 1, i] = 1.0
    for i in range(5, MAX_NODES):
        if not node_mask[i]:
            continue
        e0, e1 = node_spans[i]
        for w_i in range(1, 5):
            w0, w1 = node_spans[w_i]
            if e0 <= w1 and w0 <= e1:
                adj[i, w_i] = adj[w_i, i] = 1.0

    # Row-normalize adjacency for clean graph message passing
    deg = np.maximum(adj.sum(axis=1, keepdims=True), 1.0)
    adj_norm = adj / deg

    return {
        "seq": seq.astype(np.float32),               # (121, 16)
        "geom": geom.astype(np.float32),             # (8,)
        "node_feats": node_feats.astype(np.float32), # (10, 26)
        "node_spans": node_spans.astype(np.int32),   # (10, 2)
        "node_mask": node_mask,                      # (10,)
        "adj": adj_norm.astype(np.float32),          # (10, 10)
    }
