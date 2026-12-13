"""Render the README diagrams from published records and the portable repair policy."""

import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Shape

from counterfactual.figures import plt, style
from counterfactual.relay_adaptive import adaptive_forecast
from counterfactual.relay_forecast import forecast, layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
INK, SLATE, LINE = "#283a43", "#52656e", "#82949a"
BLUE, TEAL, VIOLET, CORAL = "#486f9a", "#267966", "#73548d", "#b15d42"


def read(relative):
    return json.loads((ROOT / relative).read_text())


def canvas(height):
    fig = plt.figure(figsize=(12, height / 80), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 960), ylim=(height, 0))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=13, color=INK, align="center", **kwargs):
    ax.text(x, y, text, fontsize=size, color=color, ha=align, va="center", **kwargs)


def arrow(ax, x, y, end_x, end_y, color=LINE, dashed=False):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (end_x, end_y),
            arrowstyle="-|>",
            mutation_scale=10,
            lw=1.1,
            color=color,
            linestyle=(0, (3, 3)) if dashed else "-",
        )
    )


def encoder(ax, x, y, w, h, title, tint, edge):
    # Rounded output face distinguishes a learned map from a tensor or physical field.
    vertices = [
        (x, y),
        (x + w * 0.68, y),
        (x + w, y),
        (x + w, y + h / 2),
        (x + w, y + h),
        (x + w * 0.68, y + h),
        (x, y + h),
        (x, y),
    ]
    codes = [
        Shape.MOVETO,
        Shape.LINETO,
        Shape.CURVE3,
        Shape.CURVE3,
        Shape.CURVE3,
        Shape.CURVE3,
        Shape.LINETO,
        Shape.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Shape(vertices, codes), fc=tint, ec=edge, lw=1.05))
    label(ax, x + w * 0.46, y + h / 2, title, 14)


def tiles(ax, x, y, tint):
    # Diagrammatic feature cells. Layer and color distinguish tensors, not values.
    for dx, dy in [(-10, -7), (0, 0)]:
        for i in range(4):
            for j in range(3):
                left = x + dx + 10 * i
                top = y + dy + 11 * j - 2 * i
                ax.add_patch(
                    Polygon(
                        [
                            (left, top),
                            (left + 10, top - 2),
                            (left + 10, top + 9),
                            (left, top + 11),
                        ],
                        fc=tint if (i + j) % 3 else "white",
                        ec=SLATE,
                        lw=0.6,
                    )
                )


def playfield(ax, scene, x, y, w, h, *, edit=0.0, paths=(), receiver=None):
    ax.add_patch(Rectangle((x, y), w, h, fc="#f7f9f7", ec="#b1bdbb", lw=0.8))
    # One isotropic transform preserves physical geometry in the miniature.
    scale = min((w - 8) / 6, (h - 6) / 4)
    origin = np.array([x + w / 2 - 3 * scale, y + h / 2 + 2 * scale])

    def pixels(data):
        return origin + np.asarray(data) * [scale, -scale]

    for seg in scene["segments"]:
        xy = pixels([seg["a"], seg["b"]])
        ax.plot(*xy.T, color=SLATE, lw=1.8, solid_capstyle="round")
    bumper = scene["bumper"]
    center = pixels(np.array(bumper["position"]) + [edit, 0])
    ax.add_patch(
        Circle(center, bumper["radius"] * scale, fc="#e8b787", ec=CORAL, lw=0.9)
    )
    for path, color, dashes in paths:
        xy = pixels(np.asarray(path)[:, :2])
        (line,) = ax.plot(*xy.T, color=color, lw=1.7, ls=dashes, solid_capstyle="round")
        line.set_clip_path(Rectangle((x, y), w, h, transform=ax.transData))
    ball = scene["ball"]
    ax.add_patch(
        Circle(
            pixels(ball["position"]),
            ball["radius"] * scale,
            fc=BLUE,
            ec="white",
            lw=0.6,
        )
    )
    if receiver:
        ax.add_patch(
            Circle(
                pixels(receiver.position),
                receiver.radius * scale,
                fc="#e1f1e9",
                ec=TEAL,
                lw=1.3,
            )
        )


def save(fig, name, description):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUT / f"{name}.svg",
        facecolor="white",
        metadata={
            "Title": name.replace("-", " ").title(),
            "Description": description,
            "Date": None,
            "Creator": "Counterfactual Machine",
        },
    )
    plt.close(fig)


def learning():
    example = read("artifacts/architecture/gallery.json")["success"]
    scene, edit = example["scene"], example["edit_m"]
    fig, ax = canvas(307)
    # The upper path is available at inference; targets below are observed during fitting.
    label(ax, 25, 22, "Predicting the effect of a bumper edit", 21, align="left")
    ax.plot([25, 933], [44, 44], color="#dbe3e1", lw=0.8)
    playfield(ax, scene, 26, 71, 96, 64)
    playfield(ax, scene, 61, 87, 96, 64, edit=edit)
    label(ax, 89, 168, "Original + edited scene", 12)
    arrow(ax, 165, 109, 208, 109)
    encoder(ax, 214, 77, 126, 63, "Shared\nencoder", "#e5edf3", BLUE)
    arrow(ax, 344, 109, 389, 109)
    tiles(ax, 405, 98, "#c5d8e6")
    label(ax, 425, 157, "Local geometry", 12)
    label(ax, 425, 172, "and motion", 12)
    arrow(ax, 453, 109, 496, 109)
    encoder(ax, 502, 77, 126, 63, "Rollout\npredictor", "#e4f0eb", TEAL)
    arrow(ax, 634, 109, 727, 109)
    playfield(
        ax,
        scene,
        736,
        65,
        148,
        87,
        edit=edit,
        paths=[(example["predicted"], TEAL, "--")],
    )
    label(ax, 810, 168, "Edited trajectory", 12)
    playfield(
        ax,
        scene,
        26,
        202,
        125,
        76,
        edit=edit,
        paths=[(example["original"], BLUE, "-"), (example["verified"], TEAL, "-")],
    )
    label(ax, 89, 293, "Observed futures", 12)
    arrow(ax, 159, 239, 208, 239)
    encoder(ax, 214, 207, 126, 63, "Target\nencoder", "#efeaf4", VIOLET)
    arrow(ax, 276, 146, 276, 201, VIOLET, True)
    label(ax, 284, 176, "EMA", 10, VIOLET, "left")
    arrow(ax, 344, 239, 389, 239, VIOLET, True)
    tiles(ax, 405, 230, "#d2c2e0")
    label(ax, 425, 283, "Target embeddings", 12)
    arrow(ax, 454, 239, 722, 239, VIOLET, True)
    label(ax, 512, 257, "Stop gradient", 11, VIOLET)
    ax.plot([566, 566, 698], [145, 197, 197], ls=(0, (3, 3)), color=TEAL, lw=1.1)
    arrow(ax, 698, 197, 744, 223, TEAL, True)
    label(ax, 636, 186, "Predicted embeddings", 11, TEAL)
    ax.add_patch(Rectangle((731, 222), 177, 36, fc="#f6f1f7", ec=VIOLET, lw=1))
    label(ax, 820, 240, "Embedding loss", 14)
    label(ax, 820, 279, "Joint training only", 11, VIOLET)
    save(
        fig,
        "learning-from-edits",
        "Shared encoders and physically constrained rollouts. The optional future-embedding loss uses observed simulator targets only during training.",
    )


def contact():
    # First held-out edit in saved order with contact probability between .15 and .85.
    base = "artifacts/relay-encounter"
    report = read(f"{base}/probability.json")
    pred = report["predictions"]["context"]
    probs = np.asarray(pred["probability"])
    i, j = np.argwhere((probs > 0.15) & (probs < 0.85))[0]
    parent = int(report["test_parent_start"] + i)
    row = read(f"{base}/parents/{parent}.json")["rows"][j]
    world = layout(parent, elevated=True)
    edit = row["edit_m"]
    xy = forecast(world, [edit], [world.receiver.mass], 960, pair_enabled=False)[0][
        0, :, 0
    ]
    mu, scale = 1000 * pred["location_m"][i][j], 1000 * pred["scale_m"][i][j]
    fig, ax = canvas(247)
    label(ax, 25, 22, "From a near miss to a probability", 21, align="left")
    ax.plot([25, 933], [44, 44], color="#dbe3e1", lw=0.8)
    playfield(
        ax,
        world.scene.model_dump(),
        25,
        68,
        152,
        99,
        edit=edit,
        paths=[(xy, BLUE, "--")],
        receiver=world.receiver,
    )
    label(ax, 101, 187, f"Bumper shift   {edit * 1000:+.0f} mm", 12)
    arrow(ax, 182, 118, 215, 118)
    label(ax, 290, 84, "Closest clearance", 14)
    for y, hz, color in [(116, "480", BLUE), (144, "960", TEAL)]:
        ax.plot([227, 242], [y, y], lw=2, color=color)
        label(ax, 249, y, f"{hz} Hz", 12, SLATE, "left")
        gap = row["forecast"][hz][0] * 1000
        label(ax, 362, y, f"{gap:+.1f} mm", 13, color, "right")
    label(ax, 292, 185, "Pass-through forecasts", 12)
    arrow(ax, 369, 118, 400, 118)
    encoder(ax, 405, 88, 133, 61, "Conditional\ndistribution", "#e6f0eb", TEAL)
    label(ax, 470, 185, "Location + scale", 12)
    arrow(ax, 544, 118, 576, 118)
    left, right = 588, 764
    mid = (left + right) / 2
    x = np.linspace(-4 * scale, 4 * scale, 161)
    z = (x - mu) / scale
    density = (1 + z * z / 2) ** -1.5
    xx = mid + x / (4 * scale) * (right - left) / 2
    yy = 153 - 74 * density
    ax.fill_between(xx, yy, 153, color="#e8edf0")
    ax.fill_between(xx, yy, 153, where=x <= 0, color="#bba5ca")
    ax.plot(xx, yy, color=VIOLET, lw=1.6)
    ax.plot([left, right], [153, 153], color=SLATE, lw=0.9)
    ax.plot([mid, mid], [76, 157], color=SLATE, ls=":", lw=0.9)
    label(ax, mid, 167, "0", 10, SLATE)
    label(ax, mid, 188, "Signed clearance (mm)", 12)
    for v in (-10, 10):
        pixel = mid + v / (4 * scale) * (right - left) / 2
        ax.plot([pixel, pixel], [153, 157], color=SLATE, lw=0.7)
        label(ax, pixel, 167, f"{v:+d}", 10, SLATE)
    arrow(ax, 772, 118, 802, 118)
    label(ax, 866, 106, f"{probs[i, j]:.0%}", 27, VIOLET)
    label(ax, 866, 139, "contact probability", 12)
    check = row["reference"]["1920"][0] * 1000
    label(
        ax,
        25,
        225,
        f"Shelf {parent}   ·   The 1920 Hz reference measured {check:.1f} mm of clearance.",
        12,
        SLATE,
        "left",
    )
    save(
        fig,
        "contact-probability",
        "A measured held-out edit. The shaded area is the fitted Student-t probability of zero or negative clearance.",
    )


def _mini_landscape(ax, x, y, w, h, grid_mm, y_true, y_pred, sd_pred, u_probe, pred_col, pred_ls, pred_tag):
    ax.add_patch(Rectangle((x, y), w, h, fc="#f7f9f7", ec="#b1bdbb", lw=0.8))
    pad_l, pad_r, pad_t, pad_b = 10, 8, 8, 16
    gx = np.asarray(grid_mm, dtype=float)
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    sp = np.asarray(sd_pred, dtype=float)
    ymax = 1320.0

    def map_x(val):
        return x + pad_l + (val - gx.min()) / (gx.max() - gx.min()) * (w - pad_l - pad_r)

    def map_y(val):
        clipped = np.clip(val, 0.0, ymax)
        return y + h - pad_b - (clipped / ymax) * (h - pad_t - pad_b)

    px = map_x(gx)
    ax.plot([x + pad_l, x + w - pad_r], [map_y(0.0), map_y(0.0)], color="#cfd8d6", lw=0.7)
    # Probe vertical marker
    ux = map_x(u_probe)
    ax.plot([ux, ux], [y + pad_t, y + h - pad_b], color=CORAL, ls="-.", lw=1.1, alpha=0.85)
    # Uncertainty band
    y_lo = map_y(np.maximum(0.0, yp - sp))
    y_hi = map_y(yp + sp)
    ax.fill_between(px, y_hi, y_lo, color=pred_col, alpha=0.18, lw=0)
    # Curves
    ax.plot(px, map_y(yt), color=INK, lw=1.6, solid_capstyle="round")
    ax.plot(px, map_y(yp), color=pred_col, lw=1.5, ls=pred_ls, solid_capstyle="round")
    # Highlight probe point on predicted curve
    p_idx = int(np.argmin(np.abs(gx - u_probe)))
    ax.scatter([ux], [map_y(yp[p_idx])], color=CORAL, edgecolors="white", s=22, lw=0.7, zorder=6)
    # Compact inline key in empty upper-left corner
    ax.plot([x + 12, x + 24], [y + 16, y + 16], color=INK, lw=1.5)
    label(ax, x + 28, y + 16, "true", 8.5, INK, "left")
    ax.plot([x + 12, x + 24], [y + 29, y + 29], color=pred_col, lw=1.5, ls=pred_ls)
    label(ax, x + 28, y + 29, pred_tag, 8.5, pred_col, "left")
    label(ax, x + w / 2, y + h - 6.5, "bumper shift u", 8.5, SLATE)


def abduction():
    report = read("artifacts/abduction-smc-active/results.json")
    g = report["gallery"]
    parent = int(g["parent"])
    tp = g["true_params"]
    pt = g["passive_theta"]
    at = g["active_theta"]
    u_probe_m = g["u_probe_mm"] / 1000.0
    world = layout(parent, elevated=True)

    # Simulate exact striker + receiver paths for u=0 and u=u_probe under true hidden params
    paths, _, _, _ = adaptive_forecast(
        world,
        [0.0, u_probe_m],
        [tp[0], tp[0]],
        1920,
        restitution_scale=[tp[1], tp[1]],
        friction_scale=[tp[2], tp[2]],
        record_events=False,
    )

    fig, ax = canvas(366)
    label(ax, 25, 22, "Guessing hidden physics from one drop, then picking one probe", 20, align="left")
    ax.plot([25, 935], [44, 44], color="#dbe3e1", lw=0.8)

    # --- Row 1: Passive 1-drop abduction (u = 0) ---
    playfield(
        ax,
        world.scene.model_dump(),
        25,
        66,
        146,
        92,
        edit=0.0,
        paths=[(paths[0, :, 0], BLUE, "-")],
        receiver=world.receiver,
    )
    label(ax, 98, 173, "One noisy drop (u = 0)", 11.5)
    arrow(ax, 176, 112, 206, 112)

    encoder(ax, 211, 80, 126, 64, "Event-graph\nGNN", "#e5edf3", BLUE)
    label(ax, 274, 173, "First guess", 11.5)
    arrow(ax, 342, 112, 372, 112)

    ax.add_patch(Rectangle((377, 80), 134, 64, fc="#e4f0eb", ec=TEAL, lw=1.05))
    label(ax, 444, 112, "Tempered SMC\n(12 + 12 drops)", 13)
    label(ax, 444, 173, "Fast event-driven solver", 11.5)
    arrow(ax, 516, 112, 548, 112)

    _mini_landscape(
        ax,
        554,
        64,
        186,
        96,
        g["grid_mm"],
        g["true_travel_mm"],
        g["passive_travel_mm"],
        g["passive_sd_mm"],
        g["u_probe_mm"],
        BLUE,
        ":",
        "passive",
    )
    label(ax, 647, 173, f"Passive fit ({g['passive_rmse_mm']:.0f} mm err)", 11.5)
    arrow(ax, 746, 112, 778, 112, CORAL)

    ax.add_patch(Rectangle((784, 78), 150, 68, fc="#faeee9", ec=CORAL, lw=1.05))
    label(ax, 859, 102, "Pick shift with\nlargest spread", 12.5, INK)
    label(ax, 859, 131, f"probe u = {g['u_probe_mm']:+.0f} mm", 11.5, CORAL, weight="bold")

    # Stepped dashed connector from Row 1 probe choice to Row 2 active drop
    ax.plot([859, 859, 98], [148, 195, 195], color=CORAL, ls=(0, (3, 3)), lw=1.15)
    arrow(ax, 98, 195, 98, 212, CORAL, True)
    label(ax, 852, 184, "run one active probe", 10.5, CORAL, "right")

    # --- Row 2: Active 1-probe drop & 2-drop update ---
    playfield(
        ax,
        world.scene.model_dump(),
        25,
        216,
        146,
        92,
        edit=u_probe_m,
        paths=[(paths[1, :, 0], BLUE, "-"), (paths[1, :, 1], TEAL, "-")],
        receiver=world.receiver,
    )
    label(ax, 98, 322, f"Probe hits receiver ({g['u_probe_mm']:+.0f} mm)", 11.5)
    arrow(ax, 176, 262, 206, 262)

    ax.add_patch(Rectangle((211, 230), 134, 64, fc="#efeaf4", ec=VIOLET, lw=1.05))
    label(ax, 278, 262, "2-drop SMC\nupdate", 13)
    label(ax, 278, 322, "Reweight with both drops", 11.5)
    arrow(ax, 350, 262, 382, 262)

    # Parameter recovery card
    ax.add_patch(Rectangle((387, 220), 206, 84, fc="#f7f9f7", ec="#b1bdbb", lw=0.9))
    rows = [
        ("Mass", pt[0], at[0], tp[0], TEAL),
        ("Bounce", pt[1], at[1], tp[1], INK),
        ("Friction", pt[2], at[2], tp[2], SLATE),
    ]
    for idx, (name, v0, v1, vt, col) in enumerate(rows):
        ry = 238 + idx * 24
        label(ax, 398, ry, name, 11, SLATE, "left")
        label(ax, 456, ry, f"{v0:.2f} → {v1:.2f}", 11.5, col, "left")
        label(ax, 583, ry, f"({vt:.2f})", 10.5, SLATE, "right")
    label(ax, 490, 322, "Estimated → updated (true)", 11.5)
    arrow(ax, 598, 262, 628, 262)

    _mini_landscape(
        ax,
        634,
        214,
        186,
        96,
        g["grid_mm"],
        g["true_travel_mm"],
        g["active_travel_mm"],
        g["active_sd_mm"],
        g["u_probe_mm"],
        TEAL,
        "--",
        "updated",
    )
    label(ax, 727, 322, f"Updated fit ({g['active_rmse_mm']:.0f} mm err)", 11.5)
    arrow(ax, 825, 262, 853, 262, TEAL)

    ratio = g["passive_rmse_mm"] / g["active_rmse_mm"]
    label(ax, 898, 249, f"{ratio:.1f}×", 26, TEAL)
    label(ax, 898, 276, "lower error on", 11.5)
    label(ax, 898, 291, "unseen shifts", 11.5)

    label(
        ax,
        25,
        351,
        f"Shelf {parent}   ·   True hidden (mass, bounce, friction) = ({tp[0]:.2f}, {tp[1]:.2f}, {tp[2]:.2f}). "
        f"One probe hits the receiver and cuts unseen-edit error from {g['passive_rmse_mm']:.0f} to {g['active_rmse_mm']:.0f} mm.",
        11.2,
        SLATE,
        "left",
    )
    save(
        fig,
        "hidden-physics-abduction",
        "Event-graph GNN proposal, tempered SMC, and one active uncertainty-driven probe on a real held-out shelf layout.",
    )


def structural():
    """Trace a measured four-disk release into the variable-size inference model."""
    study = read("artifacts/structural-full-mass-final/results.json")
    gallery = study["galleries"]["ood_n4"]
    fig, ax = canvas(296)
    label(ax, 24, 22, "How the same encoder handles two disks or six", 21, align="left")
    ax.plot([24, 936], [44, 44], color="#dbe3e1", lw=0.8)
    for x, title in [(24, "Observed release"), (284, "Local contact graph"), (531, "Hidden physics"), (766, "Try an unseen edit")]:
        label(ax, x, 65, title, 15, align="left")

    # Use one scale for both axes, including the radii. Dots are actual noisy observations.
    def on_page(xy):
        return np.array([132, 211]) + np.asarray(xy) * [104, -104]

    for seg in gallery["segments"]:
        xy = on_page([seg["a"], seg["b"]])
        ax.plot(*xy.T, color=LINE, lw=1.5, solid_capstyle="round")
    for bumper in gallery["bumpers"]:
        ax.add_patch(Circle(on_page(bumper["pos"]), 104 * bumper["r"], fc="#f0d1b1", ec=CORAL))
    observations = np.asarray(gallery["base_obs_xy"])
    for i, color in enumerate([BLUE, TEAL, VIOLET, CORAL]):
        xy = on_page(observations[:, i])
        ax.scatter(*xy.T, s=3.5, color=color, alpha=0.70)
        start = on_page(gallery["base_gt_xy"][0][i])
        ax.add_patch(Circle(start, 104 * gallery["radii"][i], fc=color, ec="white", lw=0.65))
    label(ax, 130, 233, f"Noisy tracks · scene {gallery['seed']}", 11.5, SLATE)
    arrow(ax, 239, 147, 271, 147)

    # Show two possible event neighborhoods, rather than inferred event labels for this release.
    for y, other, tint, edge in [(117, "disk", "#e4eff7", BLUE), (171, "ramp", "#f7e9da", CORAL)]:
        ax.plot([306, 418], [y, y], color=LINE, lw=1.4, zorder=0)
        ax.add_patch(Circle((306, y), 16, fc="#e4eff7", ec=BLUE))
        label(ax, 306, y, "disk", 10)
        ax.add_patch(Polygon([(363, y-15), (382, y), (363, y+15), (344, y)], fc="#deeee7", ec=TEAL))
        label(ax, 363, y, "hit", 10)
        if other == "disk":
            ax.add_patch(Circle((418, y), 16, fc=tint, ec=edge))
        else:
            ax.add_patch(Rectangle((396, y-13), 44, 26, fc=tint, ec=edge))
        label(ax, 418, y, other, 10)
    label(ax, 363, 209, "Two contact types", 11.5, SLATE)
    label(ax, 363, 233, "Shared rule at each event", 11.5, SLATE)
    arrow(ax, 450, 147, 517, 147)
    label(ax, 484, 124, "pool", 11, SLATE)

    for y, name, params, edge, fill in [
        (119, "Each disk", "mass, bounce, friction", BLUE, "#eef4f8"),
        (178, "Whole scene", "gravity scale, air drag", TEAL, "#edf5f1"),
    ]:
        ax.add_patch(Rectangle((530, y-24), 156, 48, fc=fill, ec=edge, lw=0.9))
        label(ax, 608, y-7, name, 13, edge)
        label(ax, 608, y+10, params, 11)
    label(ax, 609, 233, "Block Gaussian proposal", 10.8, SLATE)
    arrow(ax, 694, 147, 755, 147)
    label(ax, 724, 124, "sample", 11, SLATE)
    label(ax, 767, 117, "Fit 24 particles to", 14, align="left")
    label(ax, 767, 138, "the observed tracks.", 14, align="left")
    label(ax, 767, 175, "Average the predicted", 14, align="left")
    label(ax, 767, 196, "paths by particle weight.", 14, align="left")

    ax.plot([24, 936], [250, 250], color="#dbe3e1", lw=0.8)
    label(ax, 24, 274, "With a second drop, the same encoder pools each disk’s evidence across both releases.", 13, align="left")
    save(fig, "multi-disk-inference", "One observed four-disk release, two schematic contact types, shared parameter heads and particle-based prediction.")


def _plate(title, parent, height):
    fig, ax = canvas(height)
    label(ax, 24, 22, title, 21, align="left")
    label(ax, 936, 24, f"Scene {parent}", 12, SLATE, "right")
    ax.plot([24, 936], [44, 44], color="#dbe3e1", lw=0.8)
    return fig, ax


def _drop(ax, world, tracks, cx, floor, scale, *, noisy=False, shift=(0, 0)):
    """Keep the walls, disks and bumper displacement on one physical scale."""
    def page(xy):
        return np.array([cx, floor]) + np.asarray(xy) * [scale, -scale]

    for s in world["segments"]:
        ax.plot(*page([s["a"], s["b"]]).T, color=LINE, lw=1.45, solid_capstyle="round")
    for b in world["bumpers"]:
        center = np.array(b["position"])
        if b["id"] == "bumper_1":
            center += shift
        ax.add_patch(Circle(page(center), scale * b["radius"], fc="#f0d1b1", ec=CORAL, lw=1))
    for i, (body, color) in enumerate(zip(world["bodies"], (BLUE, VIOLET, VIOLET, TEAL), strict=True)):
        xy = page(tracks[:, i])
        if noisy:
            ax.scatter(*xy.T, s=4, color=color, alpha=0.7, lw=0)
        else:
            ax.plot(*xy.T, color=color, lw=1.6, solid_capstyle="round")
        ax.add_patch(Circle(page(body["position"]), scale * body["radius"], fc=color, ec="white", lw=0.6, zorder=4))
    return page


def repair_example():
    """Reuse the matching CLI record or reproduce the example in memory."""
    from counterfactual.rank_policy import trial

    policy = read("configs/rank-policy.json")
    path = ROOT / "artifacts/ranked-worlds-560105-4/results.json"
    record = read(path) if path.is_file() else {}
    if (record.get("parent"), record.get("n"), record.get("policy")) != (560105, 4, policy):
        record = trial(560105, 4, policy)
    if record["status"] != "verified" or record["decision"]["selection"] != 7:
        raise ValueError("Scene 560105 no longer verifies the illustrated second bumper edit")
    return record


def reading_motion(record):
    """Follow the striker in the original drop, before the diagnostic probe."""
    from counterfactual.launch_inference import (
        _free,
        _impact,
        flight_window,
        infer_launch,
    )
    from counterfactual.structural_repairs import make_layout

    world, probes, _ = make_layout(record["parent"], record["n"])
    xy = np.asarray(record["observations"][0])
    cfg = record["policy"]["inference"]
    flight = flight_window(world, probes[0], xy, cfg["sigma"])
    fit = infer_launch(world, [(probes[0], xy)], cfg["prior"], cfg["sigma"])
    g, d = (fit.weights @ fit.points[:, :2])[:, None]
    tick, normal, tangent, *_ = _impact(flight, g, d, 1920)
    arc = _free(flight, np.arange(tick[0] + 1), g, d, 1920)
    fig, ax = _plate("What can we learn from one noisy drop?", record["parent"], 298)
    label(ax, 131, 66, "What we see", 15)
    page = _drop(ax, record["world"], xy, 131, 230, 114, noisy=True)
    pair = [3, 0]
    contact = xy[48, pair]

    # Match the three enlargements to locations on the observed path.
    for letter, color, anchor, badge, x, title in [
        ("A", BLUE, xy[8, 0], (153, 104), 319, "Free flight"),
        ("B", CORAL, arc[-1], (214, 165), 537, "First bounce"),
        ("C", TEAL, contact.mean(0), (156, 216), 768, "Two disks meet"),
    ]:
        ax.plot(*np.array([badge, page(anchor)]).T, color=color, lw=0.75, zorder=1)
        for center in [badge, (x, 66)]:
            ax.add_patch(Circle(center, 9, fc="white", ec=color, lw=0.9, zorder=3))
            label(ax, *center, letter, 11, color, zorder=4)
        label(ax, x + 16, 66, title, 15, align="left")

    # Fit the flight to positions, not finite differences of the noisy track.
    def zoom(p):
        return [423, 101] + (p - arc[0]) * [315, -315]

    ax.plot(*zoom(arc[:-16]).T, color=BLUE, ls="--", lw=1.5)
    ax.scatter(*zoom(xy[:flight.impact_frame, 0]).T, s=17, fc="white", ec=BLUE, lw=1, zorder=3)
    arrow(ax, *zoom(arc[-23]), *zoom(arc[-1]), BLUE)
    pos = zoom(arc[9 * 32])
    arrow(ax, *pos, pos[0], pos[1] + 58, VIOLET)
    label(ax, pos[0] + 6, pos[1] + 45, "gravity", 12, VIOLET, "left")
    direction = zoom(arc[9 * 32 - 1]) - pos
    tail = pos - [23, 7]
    ax.plot(*np.array([pos, tail]).T, color=LINE, lw=0.75, ls=":")
    arrow(ax, *tail, *(tail + 45 * direction / np.linalg.norm(direction)), TEAL)
    label(ax, tail[0] + 3, tail[1] - 21, "drag", 12, TEAL, "right")

    # The normal and tangent indicate directions, not impulse magnitudes.
    n, t = normal[0] * [1, -1], tangent[0] * [1, -1]
    b = flight.surface
    center = np.array([590, 198])
    radius = 28
    point = center + radius * n
    disk = point + radius * flight.radius / b.radius * n
    ax.add_patch(Circle(center, radius, fc="#f0d1b1", ec=CORAL, lw=1.1))
    ax.add_patch(Circle(disk, radius * flight.radius / b.radius, fc="#e5edf3", ec=BLUE, lw=1.2))
    ax.plot(*np.array([center, disk + 46 * n]).T, color=LINE, lw=0.8, ls=":")
    ax.plot(*np.array([point + 56 * t, point - 68 * t]).T, color=LINE, lw=0.8, ls=":")
    ax.plot(*np.array([point + 8 * n, point + 8 * (n - t), point - 8 * t]).T, color=LINE, lw=0.8)
    arrow(ax, *point, *(point + 74 * n), BLUE)
    arrow(ax, *point, *(point - 68 * t), CORAL)
    ax.scatter(*point, s=14, color=INK, zorder=4)
    label(ax, 604, 106, "normal", 12, BLUE, "left")
    label(ax, 641, 187, "tangent", 12, CORAL)

    # Frame 48 is the detected contact window for this pair. Use the same
    # three-frame horizontal velocity differences as the momentum control.
    delta = 20 * (xy[51, pair, 0] - 2 * contact[:, 0] + xy[45, pair, 0])
    axis = (contact[1] - contact[0]) * [1, -1]
    axis /= np.linalg.norm(axis)
    label(ax, 833, 104, "Change in horizontal velocity", 11.5, SLATE)
    for i, dv, edge, fill in zip(pair, delta, (TEAL, BLUE), ("#e1f1e9", "#e5edf3")):
        radius = 600 * world.bodies[i].radius
        c = [838, 173] + np.sign(dv) * radius * axis
        ax.add_patch(Circle(c, radius, fc=fill, ec=edge, lw=1.2))
        arrow(ax, *c, c[0] + 99 * dv, c[1], edge)
        label(ax, c[0] + 47 * dv, 132, f"{dv:+.2f} m/s".replace("-", "−"), 12, edge)

    for x, text in [
        (131, "We record each disk’s position\n60 times a second."),
        (365, "The arc helps us estimate\ngravity and air drag."),
        (590, "We split the kick into two parts\nto infer bounce and friction."),
        (830, "We can estimate the mass ratio,\nbut not either mass on its own."),
    ]:
        label(ax, x, 263, text, 12.5)
    save(
        fig,
        "reading-motion",
        "Scene 560105: noisy positions, a fitted free flight, the contact frame at the bumper "
        "and the measured horizontal velocity changes at the lower shelf.",
    )


def _bumper_detail(ax, record, cx, edited):
    """Show the same patch of shelf at the closest recorded approach, before and after."""
    world = record["world"]
    edit = record["offsets"][0]
    shift = np.array([edit["dx"], edit["dy"]]) if edited else np.zeros(2)
    tracks = np.array(record["edited_xy" if edited else "original_xy"][1])
    page = _drop(ax, world, tracks, cx, 234, 110, shift=shift)
    bumper = world["bumpers"][1]
    old = np.array(bumper["position"])
    receiver = tracks[:, 3]
    closest = np.linalg.norm(receiver - (old + shift), axis=1).argmin()
    ax.add_patch(Circle(page(receiver[-1]), 110 * world["bodies"][3]["radius"], fc="white", ec=TEAL, zorder=4))

    center = np.array([cx - 52, 130])
    lens = Circle(center, 39, fc="white", ec="#b1bdbb", lw=0.9)
    ax.add_patch(lens)
    ax.plot(*np.array([center + [0, 39], page(old + shift) - [0, 6]]).T, color=LINE, lw=0.8, ls=":")

    def zoom(p):
        return center + (p - old + [0.0125, 0.03]) * [360, -360]

    shelf = next(s for s in world["segments"] if s["id"] == "shelf_low")
    y = shelf["a"][1] + shelf["radius"]
    ax.plot(*zoom(np.array([[shelf["a"][0], y], [shelf["b"][0], y]])).T, color=LINE, lw=1, clip_path=lens)
    if edited:
        ax.add_patch(Circle(zoom(old), 360 * bumper["radius"], fc="none", ec=CORAL, ls="--", lw=0.85))
        arrow(ax, *(zoom(old) + [22, -5]), *(zoom(old + shift) + [22, -5]), CORAL)
    ax.add_patch(Circle(zoom(old + shift), 360 * bumper["radius"], fc="#f0d1b1", ec=CORAL))
    ax.add_patch(Circle(zoom(receiver[closest]), 360 * world["bodies"][3]["radius"], fc="#e1f1e9", ec=TEAL))
    arrow(ax, *(zoom(receiver[closest]) + [10, 0]), *(zoom(receiver[closest]) - [10, 0]), TEAL)


def sparse_search(record):
    """One square for each possible (execution offset, world) query."""
    decision = record["decision"]
    fig, ax = _plate("Which futures can we skip?", record["parent"], 333)
    label(ax, 126, 66, "The original drop", 15)
    label(ax, 480, 66, "Try eight edits in eight possible worlds", 15)
    label(ax, 834, 66, "Move the second bumper", 15)
    _bumper_detail(ax, record, 126, False)
    _bumper_detail(ax, record, 834, True)

    # Each edit has a center column followed by its four or eight corners.
    # Sort worlds by query priority so the stopping point reads top to bottom.
    order = np.argsort(-np.asarray(decision["weights"]), kind="stable")
    ran = set(map(tuple, decision["queried_pairs"]))
    groups = []
    for i, command in enumerate(decision["commands"]):
        a, b = command["span"]
        x = 281 + a * 7.5 + 6 * i
        right = x + (b - a) * 7.5 - 1.6
        groups.append((x, right))
        color = TEAL if i == decision["selection"] else BLUE
        label(ax, (x + right) / 2, 122, str(i + 1), 12, color)
        for j in range(a, b):
            for row, k in enumerate(order):
                used = (j, k) in ran
                ax.add_patch(Rectangle(
                    (x + (j - a) * 7.5, 134 + row * 8), 5.9, 6.4,
                    fc=color if used else "white", ec=color if used else "#bdcbce", lw=0.55,
                ))
    for first, last, name in [(0, 2, "Bumper 1"), (3, 4, "Ramp"), (5, 6, "Launch"), (7, 7, "Bumper 2")]:
        a, b = groups[first][0], groups[last][1]
        label(ax, (a + b) / 2, 93, name, 11.5, SLATE)
        ax.plot([a, a, b, b], [111, 106, 106, 111], color=LINE, lw=0.8)
    for x, name, color in [(316, "Simulated", BLUE), (437, "Skipped", None), (542, "Chosen edit", TEAL)]:
        ax.add_patch(Rectangle((x, 214), 8, 8, fc=color or "white", ec=color or LINE, lw=0.8))
        label(ax, x + 14, 218, name, 12, SLATE, "left")

    goal = record["policy"]["goal_m"] * 1000
    label(ax, 126, 256, f"{1000 * record['original_m'][1]:.1f} mm of receiver travel", 13)
    label(ax, 480, 256, f"{len(ran)} of {decision['full_forecast_calls']} forecasts needed", 14, BLUE)
    label(ax, 834, 256, f"{record['worst_m'] * 1000:.1f} mm at worst", 13, TEAL)
    ax.plot([24, 936], [278, 278], color="#dbe3e1", lw=0.8)
    start = decision["commands"][decision["selection"]]["span"][0]
    rejected = sum(j < start for j, _ in ran)
    label(ax, 24, 305, f"It took {rejected} forecasts to rule out seven edits. The last one cleared the "
          f"{goal:.0f} mm goal on all {record['reference_checks']} checks.", 13, align="left")
    save(
        fig,
        "sparse-search",
        "Each row is a possible world. Each column is an edit at its center or one execution corner. "
        "Moving the lower bumper lets the receiver roll underneath it in scene 560105.",
    )


if __name__ == "__main__":
    style()
    plt.rcParams.update(
        {"svg.hashsalt": "counterfactual-machine-overview", "svg.fonttype": "none"}
    )
    learning()
    contact()
    abduction()
    structural()
    repair = repair_example()
    reading_motion(repair)
    sparse_search(repair)
