"""Edit-manifold 1D chain CRF and bifurcation-aware multi-branch conformal prediction."""

import numpy as np
import torch

from .relay_adaptive import adaptive_forecast

NODE_FEATURES = (
    "is_face",
    "is_end",
    "is_bypass",
    "has_transfer",
    "prior_floor",
    "prior_transfer",
    "travel_m",
    "abs_edge_margin_m",
    "shelf_time_s",
    "shelf_nx",
    "shelf_ny",
    "log_shelf_events",
    "min_pair_gap_m",
    "min_nbr_travel_diff_m",
    "max_nbr_travel_diff_m",
    "nbr_route_diff",
    "nbr_transfer_diff",
    "nbr_edge_sign_flip",
    "rate_travel_diff_m",
    "rate_transfer_diff",
)

EDGE_FEATURES = (
    "bias",
    "route_diff",
    "transfer_diff",
    "edge_sign_flip",
    "travel_jump_m",
    "min_abs_edge_m",
)

ARMS = ("unimodal_const", "unimodal_slope", "heuristic_multibranch", "crf_multibranch")


def interior_grid(world, count, epsilon_m):
    """Symmetric interior edit grid where every point has a complete +/-epsilon neighborhood."""
    span = world.scene.ball.radius - epsilon_m
    if span <= 0:
        raise ValueError("Execution tolerance exceeds edit bound")
    return np.linspace(-span, span, count)


def encode_manifold(world, grid):
    """Extract reflection-invariant Event-Graph node and edge features across all sibling edits."""
    path1920, pair1920, travel1920, _, events = adaptive_forecast(
        world, grid, world.receiver.mass, 1920, record_events=True
    )
    _, pair3840, travel3840, _ = adaptive_forecast(
        world, grid, world.receiver.mass, 3840, record_events=False
    )

    n = len(grid)
    shelf = next(s for s in world.scene.segments if s.id == "shelf")
    left, right = sorted((float(shelf.a[0]), float(shelf.b[0])))

    first_shelf = [None] * n
    first_floor_tick = np.full(n, -1, dtype=int)
    shelf_counts = np.zeros(n, dtype=int)
    for ev in events:
        if ev.body_a != 0:
            continue
        if ev.target == "shelf":
            shelf_counts[ev.row] += 1
            if first_shelf[ev.row] is None:
                first_shelf[ev.row] = ev
        elif ev.target == "floor" and first_floor_tick[ev.row] < 0:
            first_floor_tick[ev.row] = ev.tick

    # Min striker-receiver surface gap across the 60 Hz sampled path
    r_sum = world.scene.ball.radius + world.receiver.radius
    pair_dist = np.linalg.norm(path1920[:, :, 0] - path1920[:, :, 1], axis=-1)
    min_pair_gap = np.maximum(0.0, pair_dist.min(axis=1) - r_sum)

    routes = np.full(n, 2, dtype=int)  # 0=face, 1=end, 2=bypass
    edge_signed = np.full(n, 0.25, dtype=float)
    shelf_time = np.full(n, 2.0, dtype=float)
    shelf_nx = np.zeros(n, dtype=float)
    shelf_ny = np.zeros(n, dtype=float)
    prior_floor = np.zeros(n, dtype=float)
    prior_transfer = np.zeros(n, dtype=float)

    for i in range(n):
        ev = first_shelf[i]
        if ev is not None:
            routes[i] = 1 if ev.edge_margin_m > 0.0 else 0
            edge_signed[i] = ev.edge_margin_m
            shelf_time[i] = ev.time_s
            shelf_nx[i] = world.direction * ev.normal[0]
            shelf_ny[i] = ev.normal[1]
            prior_floor[i] = float(0 <= first_floor_tick[i] < ev.tick)
            prior_transfer[i] = float(0 <= pair1920[i] < ev.tick)
        else:
            # Closest pass to shelf capsule for bypass edits
            px = path1920[i, :, 0, 0]
            py = path1920[i, :, 0, 1]
            cx = np.clip(px, left, right)
            d = np.hypot(px - cx, py - shelf.a[1])
            k = int(np.argmin(d))
            edge_signed[i] = float(max(left - px[k], px[k] - right))
            shelf_time[i] = k / 60.0
            prior_floor[i] = float(first_floor_tick[i] >= 0)
            prior_transfer[i] = float(pair1920[i] >= 0)

    has_tr = (pair1920 >= 0).astype(float)
    has_tr_3840 = (pair3840 >= 0).astype(float)
    rate_tr_diff = np.abs(travel1920 - travel3840)
    rate_hit_diff = np.abs(has_tr - has_tr_3840)

    # Neighbor-coupled features along the 1D edit manifold
    min_nbr_diff = np.zeros(n, dtype=float)
    max_nbr_diff = np.zeros(n, dtype=float)
    nbr_route_diff = np.zeros(n, dtype=float)
    nbr_tr_diff = np.zeros(n, dtype=float)
    nbr_edge_flip = np.zeros(n, dtype=float)
    for i in range(n):
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < n]
        diffs = [abs(travel1920[i] - travel1920[j]) for j in nbrs]
        min_nbr_diff[i] = min(diffs)
        max_nbr_diff[i] = max(diffs)
        nbr_route_diff[i] = float(any(routes[i] != routes[j] for j in nbrs))
        nbr_tr_diff[i] = float(any(has_tr[i] != has_tr[j] for j in nbrs))
        nbr_edge_flip[i] = float(any(edge_signed[i] * edge_signed[j] < 0.0 for j in nbrs))

    node_x = np.column_stack(
        (
            (routes == 0).astype(float),
            (routes == 1).astype(float),
            (routes == 2).astype(float),
            has_tr,
            prior_floor,
            prior_transfer,
            travel1920,
            np.abs(edge_signed),
            shelf_time,
            shelf_nx,
            shelf_ny,
            np.log1p(shelf_counts),
            min_pair_gap,
            min_nbr_diff,
            max_nbr_diff,
            nbr_route_diff,
            nbr_tr_diff,
            nbr_edge_flip,
            rate_tr_diff,
            rate_hit_diff,
        )
    )

    edge_x = np.zeros((n - 1, len(EDGE_FEATURES)), dtype=float)
    for i in range(n - 1):
        edge_x[i] = [
            1.0,
            float(routes[i] != routes[i + 1]),
            float(has_tr[i] != has_tr[i + 1]),
            float(edge_signed[i] * edge_signed[i + 1] < 0.0),
            abs(travel1920[i + 1] - travel1920[i]),
            min(abs(edge_signed[i]), abs(edge_signed[i + 1])),
        ]

    return {
        "node_x": node_x,
        "edge_x": edge_x,
        "travel_1920": travel1920,
        "travel_3840": travel3840,
        "routes": routes,
        "has_transfer": has_tr.astype(bool),
        "edge_signed": edge_signed,
        "min_nbr_diff": min_nbr_diff,
        "max_nbr_diff": max_nbr_diff,
        "rate_travel_diff": rate_tr_diff,
    }


def _crf_potentials(node_z, edge_z, w_u, b_u, w_e):
    """Return unary (N, 2) and pairwise (N-1, 2, 2) log-potentials for binary chain CRF."""
    unary_pos = node_z @ w_u + b_u  # (N,)
    unary = torch.stack((torch.zeros_like(unary_pos), unary_pos), dim=-1)  # (N, 2)
    # Symmetric pairwise potential tensor of shape (N-1, 2, 2) preserves reflection equivariance
    raw_pair = torch.einsum("ed,dij->eij", edge_z, w_e)
    pair = 0.5 * (raw_pair + raw_pair.transpose(-1, -2))
    return unary, pair


def crf_log_partition_and_marginals(unary, pair):
    """Exact forward-backward inference on a 1D binary chain CRF."""
    n = unary.shape[0]
    alpha = [unary[0]]
    for i in range(1, n):
        # alpha[i][k] = unary[i, k] + logsumexp_j (alpha[i-1][j] + pair[i-1, j, k])
        scores = alpha[-1][:, None] + pair[i - 1]
        alpha.append(unary[i] + torch.logsumexp(scores, dim=0))
    log_z = torch.logsumexp(alpha[-1], dim=0)

    beta = [torch.zeros(2, dtype=unary.dtype)]
    for i in range(n - 2, -1, -1):
        scores = pair[i] + (unary[i + 1] + beta[-1])[None, :]
        beta.append(torch.logsumexp(scores, dim=1))
    beta.reverse()

    log_marg = torch.stack([a + b - log_z for a, b in zip(alpha, beta, strict=True)], dim=0)
    return log_z, torch.exp(log_marg)[:, 1]


def crf_nll(node_z, edge_z, labels, w_u, b_u, w_e):
    unary, pair = _crf_potentials(node_z, edge_z, w_u, b_u, w_e)
    log_z, _ = crf_log_partition_and_marginals(unary, pair)
    idx = torch.arange(len(labels))
    score = unary[idx, labels].sum() + pair[idx[:-1], labels[:-1], labels[1:]].sum()
    return log_z - score


def fit_chain_crf(manifolds, labels_list, reg=0.05):
    """Fit exact regularized 1D chain CRF across parent edit manifolds via L-BFGS."""
    all_nx = np.concatenate([m["node_x"] for m in manifolds], axis=0)
    all_ex = np.concatenate([m["edge_x"] for m in manifolds], axis=0)
    nx_mean = all_nx.mean(axis=0)
    nx_sd = all_nx.std(axis=0).clip(1e-3)
    ex_mean = all_ex.mean(axis=0)
    ex_sd = all_ex.std(axis=0).clip(1e-3)
    ex_mean[0], ex_sd[0] = 0.0, 1.0  # preserve bias column

    nz_list = [
        torch.as_tensor(np.clip((m["node_x"] - nx_mean) / nx_sd, -6.0, 6.0), dtype=torch.float64)
        for m in manifolds
    ]
    ez_list = [
        torch.as_tensor(np.clip((m["edge_x"] - ex_mean) / ex_sd, -6.0, 6.0), dtype=torch.float64)
        for m in manifolds
    ]
    y_list = [torch.as_tensor(y, dtype=torch.long) for y in labels_list]

    d_n, d_e = all_nx.shape[1], all_ex.shape[1]
    w_u = torch.zeros(d_n, dtype=torch.float64, requires_grad=True)
    b_u = torch.zeros((), dtype=torch.float64, requires_grad=True)
    w_e = torch.zeros((d_e, 2, 2), dtype=torch.float64, requires_grad=True)

    opt = torch.optim.LBFGS(
        [w_u, b_u, w_e],
        max_iter=150,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        total = sum(
            crf_nll(nz, ez, y, w_u, b_u, w_e)
            for nz, ez, y in zip(nz_list, ez_list, y_list, strict=True)
        )
        loss = total / len(manifolds) + reg * (w_u.square().sum() + w_e.square().sum())
        loss.backward()
        return loss

    opt.step(closure)
    return {
        "node_features": list(NODE_FEATURES),
        "edge_features": list(EDGE_FEATURES),
        "nx_mean": nx_mean.tolist(),
        "nx_sd": nx_sd.tolist(),
        "ex_mean": ex_mean.tolist(),
        "ex_sd": ex_sd.tolist(),
        "w_u": w_u.detach().tolist(),
        "b_u": float(b_u.detach()),
        "w_e": w_e.detach().tolist(),
    }


def predict_crf_marginals(manifold, model):
    """Exact forward-backward bifurcation probability per edit node."""
    nx_mean = np.asarray(model["nx_mean"])
    nx_sd = np.asarray(model["nx_sd"])
    ex_mean = np.asarray(model["ex_mean"])
    ex_sd = np.asarray(model["ex_sd"])
    nz = torch.as_tensor(np.clip((manifold["node_x"] - nx_mean) / nx_sd, -6.0, 6.0), dtype=torch.float64)
    ez = torch.as_tensor(np.clip((manifold["edge_x"] - ex_mean) / ex_sd, -6.0, 6.0), dtype=torch.float64)
    w_u = torch.as_tensor(model["w_u"], dtype=torch.float64)
    b_u = torch.as_tensor(model["b_u"], dtype=torch.float64)
    w_e = torch.as_tensor(model["w_e"], dtype=torch.float64)
    with torch.no_grad():
        unary, pair = _crf_potentials(nz, ez, w_u, b_u, w_e)
        _, marg = crf_log_partition_and_marginals(unary, pair)
    return marg.numpy()


def candidate_branches(manifold, arm, crf_prob=None, branch_threshold=0.12):
    """Return per-edit list of (center_m, scale_m) branch specifications for conformal sets.

    Unimodal arms return 1 branch per edit; multi-branch arms activate neighboring/zero
    branches only when bifurcation risk is signaled.
    """
    t19 = manifold["travel_1920"]
    t38 = manifold["travel_3840"]
    routes = manifold["routes"]
    has_tr = manifold["has_transfer"]
    edge_s = manifold["edge_signed"]
    min_d = manifold["min_nbr_diff"]
    max_d = manifold["max_nbr_diff"]
    rate_d = manifold["rate_travel_diff"]
    n = len(t19)

    branches = []
    for i in range(n):
        if arm == "unimodal_const":
            branches.append([(float(t19[i]), 0.01)])
            continue

        if arm == "unimodal_slope":
            # Scale reflects local finite-difference variation across +/-5mm (1/3 of 15mm step) + rate gap
            s = 0.005 + 0.35 * float(max_d[i]) + float(rate_d[i])
            branches.append([(float(t19[i]), s)])
            continue

        # Smooth within-branch scale uses the calmer side so cliff neighbors don't inflate smooth branches
        s_smooth = 0.005 + 0.35 * float(min_d[i]) + float(rate_d[i])
        nbrs = [j for j in (i - 1, i + 1) if 0 <= j < n]

        if arm == "heuristic_multibranch":
            is_bif = (
                any(routes[i] != routes[j] or has_tr[i] != has_tr[j] for j in nbrs)
                or abs(edge_s[i]) < 0.03
                or rate_d[i] > 0.02
            )
        elif arm == "crf_multibranch":
            is_bif = float(crf_prob[i]) >= branch_threshold
        else:
            raise ValueError(f"Unknown arm: {arm}")

        b_list = [(float(t19[i]), s_smooth)]
        if abs(t38[i] - t19[i]) > 0.005:
            b_list.append((float(t38[i]), s_smooth))

        if is_bif:
            # Secondary branch scale adapts to branch separation and CRF probability
            p_boost = 1.0 if crf_prob is None else (0.75 + 0.75 * float(crf_prob[i]))
            s_branch = (0.015 + 0.25 * float(max_d[i]) + float(rate_d[i])) * p_boost
            for j in nbrs:
                if abs(t19[j] - t19[i]) > 0.015:
                    # Include both the neighboring mode and the midpoint interpolation on the cliff
                    b_list.append((float(t19[j]), s_branch))
                    b_list.append((0.5 * float(t19[i] + t19[j]), s_branch))
            # If near a grazing transfer (either neighbor misses or pair gap is tiny), add miss branch at 0
            if any(not has_tr[j] for j in nbrs) or (not has_tr[i]) or manifold["node_x"][i, 12] < 0.03:
                b_list.append((0.0, max(0.01, s_smooth)))
        branches.append(b_list)
    return branches


def branch_nonconformity(branches, targets):
    """Parent-level simultaneous nonconformity score across all edits and (offset, clock) realizations.

    targets has shape (N_edits, K_realizations).
    """
    worst = 0.0
    for i, b_list in enumerate(branches):
        y = targets[i]  # (K,)
        dists = np.stack([np.abs(y - c) / s for c, s in b_list], axis=0).min(axis=0)
        m = float(dists.max())
        if m > worst:
            worst = m
    return worst


def calibrate_conformal(scores, alpha=0.1):
    """Exact split-conformal finite-sample quantile over independent parent scores."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        raise ValueError("Too few calibration parents for finite conformal bound")
    return float(s[rank - 1]), rank


def merge_intervals(intervals):
    """Merge overlapping [lo, hi] intervals clipped to [0, inf) and return sorted disjoint union."""
    clipped = sorted((max(0.0, lo), max(0.0, hi)) for lo, hi in intervals if hi >= 0.0)
    if not clipped:
        return []
    merged = [list(clipped[0])]
    for lo, hi in clipped[1:]:
        if lo <= merged[-1][1]:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return [(a, b) for a, b in merged]


def prediction_sets(branches, q):
    """Build disjoint union-of-intervals conformal set per edit, plus total width and lower bound."""
    sets = []
    widths = np.empty(len(branches), dtype=float)
    lowers = np.empty(len(branches), dtype=float)
    n_components = np.empty(len(branches), dtype=int)
    for i, b_list in enumerate(branches):
        merged = merge_intervals([(c - q * s, c + q * s) for c, s in b_list])
        sets.append(merged)
        widths[i] = sum(hi - lo for lo, hi in merged)
        lowers[i] = merged[0][0] if merged else 0.0
        n_components[i] = len(merged)
    return sets, widths, lowers, n_components


def evaluate_coverage(branches, targets, q):
    """Check whether all K realizations for all N edits fall inside their conformal sets."""
    per_edit = np.empty(len(branches), dtype=bool)
    for i, b_list in enumerate(branches):
        y = targets[i]
        dists = np.stack([np.abs(y - c) / s for c, s in b_list], axis=0).min(axis=0)
        per_edit[i] = bool(np.all(dists <= q + 1e-12))
    return bool(np.all(per_edit)), per_edit


def select_minimal_edit(grid, lowers, target_travel_m, zero_idx=None):
    """Select smallest-|u| edit whose entire conformal prediction set clears target_travel_m.

    Respects the known-baseline contract: when zero_idx is supplied (known original failure),
    zero edit is excluded from candidate repairs.
    """
    candidates = [
        i
        for i in range(len(grid))
        if lowers[i] >= target_travel_m and (zero_idx is None or i != zero_idx)
    ]
    if not candidates:
        return None
    # Minimum |edit|, tie-break by larger certified lower bound, then index
    return min(candidates, key=lambda i: (round(abs(float(grid[i])), 9), -float(lowers[i]), i))
