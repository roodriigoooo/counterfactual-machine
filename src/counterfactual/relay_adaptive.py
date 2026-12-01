"""Adaptive event-driven 1920/3840 Hz solver and event-graph extractor for the two-disk relay."""

import math
from dataclasses import dataclass

import numpy as np

from .relay_world import edited_scene

GRAVITY = 9.81
SLOP = 0.001
BIAS_BASE = 0.9


@dataclass(frozen=True)
class ContactEvent:
    row: int
    tick: int
    time_s: float
    body_a: int
    target: str
    position: tuple[float, float]
    normal: tuple[float, float]
    edge_margin_m: float
    incoming_local: tuple[float, float, float]
    outgoing_local: tuple[float, float, float]
    impulse_n: float
    impulse_t: float


def _as_row_param(value, count, default):
    arr = np.full(count, default, dtype=float) if value is None else np.asarray(value, dtype=float)
    arr = np.broadcast_to(arr, (count,)).copy()
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Expected finite per-row scalar physical parameters")
    return arr


def _seg_dist_sq(px, py, sx, sy, abx, aby, inv_ab2):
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


def _body_can_skip(
    x,
    y,
    vx,
    vy,
    w,
    r,
    b_mu,
    n_ticks,
    inv_hz,
    dt_m,
    drop_y,
    sagitta_g,
    bx,
    by,
    br,
    segments,
    horiz_segments,
):
    """Test whether one disk can advance n_ticks analytically (free flight or flat rest/roll/slide)."""
    # 1. Flat horizontal segment rest / pure roll / pure slide
    if abs(vy) < 1e-11:
        for s_idx, y_seg, left, right, seg_r, seg_mu in horiz_segments:
            dist_min = r + seg_r
            dy = y - y_seg
            if dy >= 0.0 and dy * dy <= dist_min * dist_min + 1e-13:
                depth = dist_min - dy
                if depth <= SLOP - 1e-7 and left + 1e-6 <= x <= right - 1e-6:
                    vt = -vx - w * r
                    mu = b_mu * seg_mu
                    step_slip = 3.0 * mu * GRAVITY * inv_hz
                    abs_vt = abs(vt)
                    if abs_vt < 1e-11:
                        ax = 0.0
                        x1 = x + vx * dt_m
                        sag_x = 0.0
                    elif abs_vt >= n_ticks * step_slip + 1e-9:
                        ax = (mu * GRAVITY) if vt > 0.0 else (-mu * GRAVITY)
                        x1 = x + vx * dt_m + ax * (n_ticks * (n_ticks - 1) * 0.5 * inv_hz * inv_hz)
                        sag_x = abs(ax) * (n_ticks * n_ticks * 0.125 * inv_hz * inv_hz)
                    else:
                        break
                    x_lo = (x if x < x1 else x1) - sag_x
                    x_hi = (x1 if x1 > x else x) + sag_x
                    if left + 1e-6 <= x_lo and x_hi <= right - 1e-6:
                        mid_x = 0.5 * (x + x1)
                        rad = 0.5 * abs(x1 - x) + sag_x + 1e-6
                        # Check clearance from bumper and all OTHER segments
                        dbx = mid_x - bx
                        dby = y - by
                        lim_b = r + br + rad
                        if dbx * dbx + dby * dby <= lim_b * lim_b:
                            return 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        for oi, sx, sy, abx, aby, inv_ab2, sr, _se, _smu, _sid, _sl, _sr in segments:
                            if oi == s_idx:
                                continue
                            lim_s = r + sr + rad
                            if _seg_dist_sq(mid_x, y, sx, sy, abx, aby, inv_ab2) <= lim_s * lim_s:
                                return 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        return (
                            2,
                            s_idx,
                            x1,
                            y,
                            vx + ax * dt_m,
                            0.0,
                            w + 2.0 * ax * dt_m / r,
                            mid_x,
                            y,
                            rad,
                        )

    # 2. Exact free-flight parabolic jump
    x1 = x + vx * dt_m
    y1 = y + vy * dt_m - drop_y
    mid_x = 0.5 * (x + x1)
    mid_y = 0.5 * (y + y1)
    rad = 0.5 * math.hypot(x1 - x, y1 - y) + sagitta_g + 1e-6

    dbx = mid_x - bx
    dby = mid_y - by
    lim_b = r + br + rad
    if dbx * dbx + dby * dby <= lim_b * lim_b:
        return 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for _oi, sx, sy, abx, aby, inv_ab2, sr, _se, _smu, _sid, _sl, _sr in segments:
        lim_s = r + sr + rad
        if _seg_dist_sq(mid_x, mid_y, sx, sy, abx, aby, inv_ab2) <= lim_s * lim_s:
            return 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return 1, 0, x1, y1, vx, vy - GRAVITY * dt_m, w, mid_x, mid_y, rad


def _simulate_row(
    row_idx,
    x0,
    y0,
    vx0,
    vy0,
    w0,
    x1,
    y1,
    vx1,
    vy1,
    w1,
    inv0,
    inv1,
    r0,
    r1,
    e0,
    e1,
    mu0,
    mu1,
    bx,
    by,
    br,
    be,
    bmu,
    segments,
    horiz_segments,
    pair_enabled,
    hz,
    frames,
    sub_per_frame,
    bias_coef,
    iterations,
    direction,
    recv_x0,
    record_events,
    out_path,
    events,
):
    """Advance one edit row over the full horizon with exact adaptive multi-tick skips."""
    inv_hz = 1.0 / hz
    g_dt = GRAVITY * inv_hz
    r_pair = r0 + r1
    r_pair2 = r_pair * r_pair + 1e-13
    r0_b = r0 + br
    r0_b2 = r0_b * r0_b + 1e-13
    r1_b = r1 + br
    r1_b2 = r1_b * r1_b + 1e-13
    e_pair = e0 * e1
    mu_pair = mu0 * mu1
    e0_b = e0 * be
    mu0_b = mu0 * bmu
    e1_b = e1 * be
    mu1_b = mu1 * bmu
    inv_pair = inv0 + inv1
    inv_3pair = 1.0 / (3.0 * inv_pair)
    inv_3_0 = 1.0 / (3.0 * inv0)
    inv_3_1 = 1.0 / (3.0 * inv1)
    two_inv0_r0 = 2.0 * inv0 / r0
    two_inv1_r1 = 2.0 * inv1 / r1

    first_pair = -1
    maximum = 0.0
    residual_momentum = 0.0
    prev_mask0 = 0
    prev_mask1 = 0
    pair_bit = 1 << (len(segments) + 1)

    out_path[0, 0, 0] = x0
    out_path[0, 0, 1] = y0
    out_path[0, 1, 0] = x1
    out_path[0, 1, 1] = y1

    def step_ticks(start_tick, count):
        nonlocal x0, y0, vx0, vy0, w0, x1, y1, vx1, vy1, w1
        nonlocal first_pair, maximum, residual_momentum, prev_mask0, prev_mask1

        for t_off in range(1, count + 1):
            tick = start_tick + t_off
            x0 += vx0 * inv_hz
            y0 += vy0 * inv_hz
            x1 += vx1 * inv_hz
            y1 += vy1 * inv_hz

            # Build small local constraint list:
            # [a, b, nx, ny, denom, inv3d, rebound, mu, jn, jt, depth, bit, name, rev, ret, em]
            cons = []
            mask0 = 0
            mask1 = 0

            # Body 0 vs bumper
            dx = x0 - bx
            dy = y0 - by
            n2 = dx * dx + dy * dy
            if n2 <= r0_b2:
                dist = math.sqrt(n2)
                inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                nx, ny = dx * inv_d, dy * inv_d
                rev = vx0 * nx + vy0 * ny
                ret = -vx0 * ny + vy0 * nx - w0 * r0
                reb = (-rev * e0_b) if rev < 0.0 else 0.0
                cons.append([0, -1, nx, ny, inv0, inv_3_0, reb, mu0_b, 0.0, 0.0, r0_b - dist, 1, "bumper", rev, ret, 0.0])
                mask0 |= 1

            # Body 0 vs segments
            for s_idx, sx, sy, abx, aby, inv_ab2, sr, se, smu, sid, sleft, sright in segments:
                d_min = r0 + sr
                dx = x0 - sx
                dy = y0 - sy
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
                    rev = vx0 * nx + vy0 * ny
                    ret = -vx0 * ny + vy0 * nx - w0 * r0
                    reb = (-rev * (e0 * se)) if rev < 0.0 else 0.0
                    bit = 1 << s_idx
                    em = (sleft - x0) if (sleft - x0) > (x0 - sright) else (x0 - sright)
                    cons.append([0, -1, nx, ny, inv0, inv_3_0, reb, mu0 * smu, 0.0, 0.0, d_min - dist, bit, sid, rev, ret, em])
                    mask0 |= bit

            # Body 1 vs bumper
            dx = x1 - bx
            dy = y1 - by
            n2 = dx * dx + dy * dy
            if n2 <= r1_b2:
                dist = math.sqrt(n2)
                inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                nx, ny = dx * inv_d, dy * inv_d
                rev = vx1 * nx + vy1 * ny
                ret = -vx1 * ny + vy1 * nx - w1 * r1
                reb = (-rev * e1_b) if rev < 0.0 else 0.0
                cons.append([1, -1, nx, ny, inv1, inv_3_1, reb, mu1_b, 0.0, 0.0, r1_b - dist, 1, "bumper", rev, ret, 0.0])
                mask1 |= 1

            # Body 1 vs segments
            for s_idx, sx, sy, abx, aby, inv_ab2, sr, se, smu, sid, sleft, sright in segments:
                d_min = r1 + sr
                dx = x1 - sx
                dy = y1 - sy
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
                    rev = vx1 * nx + vy1 * ny
                    ret = -vx1 * ny + vy1 * nx - w1 * r1
                    reb = (-rev * (e1 * se)) if rev < 0.0 else 0.0
                    bit = 1 << s_idx
                    em = (sleft - x1) if (sleft - x1) > (x1 - sright) else (x1 - sright)
                    cons.append([1, -1, nx, ny, inv1, inv_3_1, reb, mu1 * smu, 0.0, 0.0, d_min - dist, bit, sid, rev, ret, em])
                    mask1 |= bit

            # Dynamic pair
            if pair_enabled:
                dx = x0 - x1
                dy = y0 - y1
                n2 = dx * dx + dy * dy
                if n2 <= r_pair2:
                    dist = math.sqrt(n2)
                    inv_d = 1.0 / (dist if dist > 1e-12 else 1e-12)
                    nx, ny = dx * inv_d, dy * inv_d
                    rvx = vx0 - vx1
                    rvy = vy0 - vy1
                    rev = rvx * nx + rvy * ny
                    ret = -rvx * ny + rvy * nx - (w0 * r0 + w1 * r1)
                    reb = (-rev * e_pair) if rev < 0.0 else 0.0
                    cons.append([0, 1, nx, ny, inv_pair, inv_3pair, reb, mu_pair, 0.0, 0.0, r_pair - dist, pair_bit, "pair", rev, ret, 0.0])
                    mask0 |= pair_bit
                    if first_pair < 0:
                        first_pair = tick

            vy0 -= g_dt
            vy1 -= g_dt

            nc = len(cons)
            if nc:
                # 1 iteration is mathematically exact if constraints do not share any body
                if nc == 1:
                    n_iters = 1
                elif nc == 2 and cons[0][1] < 0 and cons[1][1] < 0 and cons[0][0] != cons[1][0]:
                    n_iters = 1
                else:
                    n_iters = iterations

                for _ in range(n_iters):
                    for c in cons:
                        a, b, nx, ny, denom, inv3d, reb, mu, jn, jt = (
                            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]
                        )
                        tx, ty = -ny, nx
                        if b < 0:
                            if a == 0:
                                vn = vx0 * nx + vy0 * ny
                                vt = vx0 * tx + vy0 * ty - w0 * r0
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
                                vx0 += (dn * nx + dt_i * tx) * inv0
                                vy0 += (dn * ny + dt_i * ty) * inv0
                                w0 -= dt_i * two_inv0_r0
                            else:
                                vn = vx1 * nx + vy1 * ny
                                vt = vx1 * tx + vy1 * ty - w1 * r1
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
                                vx1 += (dn * nx + dt_i * tx) * inv1
                                vy1 += (dn * ny + dt_i * ty) * inv1
                                w1 -= dt_i * two_inv1_r1
                        else:
                            rvx = vx0 - vx1
                            rvy = vy0 - vy1
                            vn = rvx * nx + rvy * ny
                            vt = rvx * tx + rvy * ty - (w0 * r0 + w1 * r1)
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
                            dv0x = ix * inv0
                            dv0y = iy * inv0
                            dv1x = -ix * inv1
                            dv1y = -iy * inv1
                            vx0 += dv0x
                            vy0 += dv0y
                            w0 -= dt_i * two_inv0_r0
                            vx1 += dv1x
                            vy1 += dv1y
                            w1 -= dt_i * two_inv1_r1
                            imb_x = abs(dv0x / inv0 + dv1x / inv1)
                            imb_y = abs(dv0y / inv0 + dv1y / inv1)
                            if imb_x > residual_momentum:
                                residual_momentum = imb_x
                            if imb_y > residual_momentum:
                                residual_momentum = imb_y
                        c[8] = normal
                        c[9] = tangent

                for c in cons:
                    pen = c[10] - SLOP
                    if pen > 0.0:
                        scale = pen * bias_coef / c[4]
                        sx_p = scale * c[2]
                        sy_p = scale * c[3]
                        if c[1] < 0:
                            if c[0] == 0:
                                x0 += inv0 * sx_p
                                y0 += inv0 * sy_p
                            else:
                                x1 += inv1 * sx_p
                                y1 += inv1 * sy_p
                        else:
                            x0 += inv0 * sx_p
                            y0 += inv0 * sy_p
                            x1 -= inv1 * sx_p
                            y1 -= inv1 * sy_p

                if record_events:
                    for c in cons:
                        a, b, nx, ny = c[0], c[1], c[2], c[3]
                        bit = c[11]
                        prev_m = prev_mask0 if a == 0 else prev_mask1
                        if not (prev_m & bit):
                            tx, ty = -ny, nx
                            if b < 0:
                                if a == 0:
                                    vn_out = vx0 * nx + vy0 * ny
                                    vt_out = vx0 * tx + vy0 * ty - w0 * r0
                                    w_out_rim = w0 * r0
                                    w_in_rim = w_out_rim + 2.0 * c[9] * inv0
                                    px, py = x0, y0
                                else:
                                    vn_out = vx1 * nx + vy1 * ny
                                    vt_out = vx1 * tx + vy1 * ty - w1 * r1
                                    w_out_rim = w1 * r1
                                    w_in_rim = w_out_rim + 2.0 * c[9] * inv1
                                    px, py = x1, y1
                            else:
                                rvx = vx0 - vx1
                                rvy = vy0 - vy1
                                vn_out = rvx * nx + rvy * ny
                                vt_out = rvx * tx + rvy * ty - (w0 * r0 + w1 * r1)
                                w_out_rim = w0 * r0
                                w_in_rim = w_out_rim + 2.0 * c[9] * inv0
                                px, py = x0, y0
                            events.append(
                                ContactEvent(
                                    row=row_idx,
                                    tick=tick,
                                    time_s=tick * inv_hz,
                                    body_a=a,
                                    target=c[12],
                                    position=(px, py),
                                    normal=(nx, ny),
                                    edge_margin_m=c[15],
                                    incoming_local=(c[13], c[14], w_in_rim),
                                    outgoing_local=(vn_out, vt_out, w_out_rim),
                                    impulse_n=c[8],
                                    impulse_t=c[9],
                                )
                            )

            if record_events:
                prev_mask0 = mask0
                prev_mask1 = mask1

            tr = direction * (x1 - recv_x0)
            if tr > maximum:
                maximum = tr

    def advance(start_tick, n_ticks):
        nonlocal x0, y0, vx0, vy0, w0, x1, y1, vx1, vy1, w1
        nonlocal maximum, prev_mask0, prev_mask1

        if n_ticks <= 2:
            step_ticks(start_tick, n_ticks)
            return

        dt_m = n_ticks * inv_hz
        drop_y = GRAVITY * n_ticks * (n_ticks - 1) * 0.5 * inv_hz * inv_hz
        sagitta_g = GRAVITY * (n_ticks * n_ticks) * 0.125 * inv_hz * inv_hz

        r_a = _body_can_skip(
            x0, y0, vx0, vy0, w0, r0, mu0, n_ticks, inv_hz, dt_m, drop_y, sagitta_g,
            bx, by, br, segments, horiz_segments,
        )
        if r_a[0]:
            r_b = _body_can_skip(
                x1, y1, vx1, vy1, w1, r1, mu1, n_ticks, inv_hz, dt_m, drop_y, sagitta_g,
                bx, by, br, segments, horiz_segments,
            )
            if r_b[0]:
                pair_ok = True
                if pair_enabled:
                    dx = r_a[7] - r_b[7]
                    dy = r_a[8] - r_b[8]
                    lim = r_pair + r_a[9] + r_b[9]
                    pair_ok = (dx * dx + dy * dy) > lim * lim
                if pair_ok:
                    x0, y0, vx0, vy0, w0 = r_a[2], r_a[3], r_a[4], r_a[5], r_a[6]
                    x1, y1, vx1, vy1, w1 = r_b[2], r_b[3], r_b[4], r_b[5], r_b[6]
                    tr = direction * (x1 - recv_x0)
                    if tr > maximum:
                        maximum = tr
                    if record_events:
                        prev_mask0 = (1 << r_a[1]) if r_a[0] == 2 else 0
                        prev_mask1 = (1 << r_b[1]) if r_b[0] == 2 else 0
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
        out_path[frame + 1, 0, 0] = x0
        out_path[frame + 1, 0, 1] = y0
        out_path[frame + 1, 1, 0] = x1
        out_path[frame + 1, 1, 1] = y1

    return first_pair, maximum, residual_momentum


def adaptive_forecast(
    world,
    edits,
    masses,
    hz=1920,
    pair_enabled=True,
    *,
    iterations=20,
    restitution_scale=None,
    friction_scale=None,
    record_events=False,
):
    """Fast adaptive 1920/3840 Hz forecast with exact ballistic/rolling skips and optional event graph.

    Supports batched per-row edits, receiver masses, and optional material scales so both
    single-parent edit sweeps and Phase 2A posterior particle batches share one solver.
    """
    if hz < 60 or hz % 60:
        raise ValueError("Forecast rate must be a multiple of 60")
    edits, masses = np.broadcast_arrays(
        np.asarray(edits, dtype=float), np.asarray(masses, dtype=float)
    )
    if (
        edits.ndim != 1
        or not len(edits)
        or not np.isfinite(edits).all()
        or not np.isfinite(masses).all()
        or np.any(masses <= 0)
    ):
        raise ValueError("Expected 1D finite edits and positive receiver masses")
    for edit in np.unique(edits):
        edited_scene(world, float(edit))

    count = len(edits)
    scene = world.scene
    b0, b1 = scene.ball, world.receiver
    r0, r1 = float(b0.radius), float(b1.radius)
    inv0 = 1.0 / float(b0.mass)
    inv1s = 1.0 / masses

    e_scale = _as_row_param(restitution_scale, count, 1.0)
    mu_scale = _as_row_param(friction_scale, count, 1.0)
    if np.any(e_scale < 0) or np.any(mu_scale < 0):
        raise ValueError("Material scales must be non-negative")
    e0s = np.clip(float(b0.material.restitution) * e_scale, 0.0, 1.0)
    e1s = np.clip(float(b1.material.restitution) * e_scale, 0.0, 1.0)
    mu0s = np.clip(float(b0.material.friction) * mu_scale, 0.0, 1.0)
    mu1s = np.clip(float(b1.material.friction) * mu_scale, 0.0, 1.0)

    bx0, by0 = float(scene.bumper.position[0]), float(scene.bumper.position[1])
    br = float(scene.bumper.radius)
    be = float(scene.bumper.material.restitution)
    bmu = float(scene.bumper.material.friction)

    segments = []
    horiz_segments = []
    for s_idx, s in enumerate(scene.segments, 1):
        sx, sy = float(s.a[0]), float(s.a[1])
        abx, aby = float(s.b[0] - s.a[0]), float(s.b[1] - s.a[1])
        inv_ab2 = 1.0 / (abx * abx + aby * aby)
        sleft, sright = sorted((float(s.a[0]), float(s.b[0])))
        segments.append(
            (s_idx, sx, sy, abx, aby, inv_ab2, float(s.radius), float(s.material.restitution), float(s.material.friction), s.id, sleft, sright)
        )
        if s.a[1] == s.b[1]:
            horiz_segments.append(
                (s_idx, sy, sleft, sright, float(s.radius), float(s.material.friction))
            )

    frames = round(scene.horizon * 60)
    sub_per_frame = hz // 60
    bias_coef = 1.0 - BIAS_BASE ** (60.0 / hz)

    path = np.empty((count, frames + 1, 2, 2), dtype=float)
    first_pair = np.full(count, -1, dtype=int)
    maximum = np.zeros(count, dtype=float)
    events = []
    residual_momentum = 0.0

    x0_init, y0_init = float(b0.position[0]), float(b0.position[1])
    vx0_init, vy0_init = float(b0.velocity[0]), float(b0.velocity[1])
    w0_init = float(b0.angular_velocity)
    x1_init, y1_init = float(b1.position[0]), float(b1.position[1])
    vx1_init, vy1_init = float(b1.velocity[0]), float(b1.velocity[1])
    w1_init = float(b1.angular_velocity)
    direction = float(world.direction)

    for i in range(count):
        fp, mx, rm = _simulate_row(
            i,
            x0_init,
            y0_init,
            vx0_init,
            vy0_init,
            w0_init,
            x1_init,
            y1_init,
            vx1_init,
            vy1_init,
            w1_init,
            inv0,
            float(inv1s[i]),
            r0,
            r1,
            float(e0s[i]),
            float(e1s[i]),
            float(mu0s[i]),
            float(mu1s[i]),
            bx0 + float(edits[i]),
            by0,
            br,
            be,
            bmu,
            segments,
            horiz_segments,
            pair_enabled,
            hz,
            frames,
            sub_per_frame,
            bias_coef,
            iterations,
            direction,
            x1_init,
            record_events,
            path[i],
            events,
        )
        first_pair[i] = fp
        maximum[i] = mx
        if rm > residual_momentum:
            residual_momentum = rm

    if record_events:
        return path, first_pair, maximum, residual_momentum, events
    return path, first_pair, maximum, residual_momentum
