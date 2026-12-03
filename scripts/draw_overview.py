"""Render the README diagrams from published experiment records."""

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


if __name__ == "__main__":
    style()
    plt.rcParams.update(
        {"svg.hashsalt": "counterfactual-machine-overview", "svg.fonttype": "none"}
    )
    learning()
    contact()
    abduction()
    structural()
