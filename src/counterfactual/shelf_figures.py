"""Draw paired edits, full-release error and the event-frame diagnostic from saved records."""

import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, Circle, plt, save, style
from .relay_encounter import load, sha
from .shelf_decoder import ARMS


def draw(root):
    data = load(root / "results.json")
    phase = load(root / "phase.json")
    if phase["results_sha256"] != sha(root / "results.json"):
        raise ValueError("The phase audit belongs to different shelf results")
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.8, 3.85), layout="constrained")
    g = data["gallery"]
    shelf = np.array(g["shelf"])
    d = g["shelf_radius_m"]
    reference_end = np.abs(shelf[:, 0] - np.mean(np.array(g["hit_xy"])[:, 0])).argmin()
    origin = shelf[reference_end]
    shelf = shelf - origin
    arcs = [
        np.linspace(np.pi / 2, 3 * np.pi / 2, 60),
        np.linspace(-np.pi / 2, np.pi / 2, 60),
    ]
    outline = np.concatenate(
        [
            point + d * np.column_stack((np.cos(a), np.sin(a)))
            for point, a in zip(shelf, arcs, strict=True)
        ]
    )
    ax.fill(*outline.T, color="#e7e8e6", ec=GREY, lw=0.9)
    limits = []
    for xy, hit, route, edit, color in zip(
        g["xy"], g["hit_xy"], g["routes"], g["edit_mm"], (BLUE, RUST), strict=True
    ):
        path, at = np.array(xy) - origin, np.array(hit) - origin
        ax.plot(*path.T, color=color, label=f"{edit:+.0f} mm · {route}")
        ax.scatter(*at, color=color, s=19)
        ax.add_patch(
            Circle(at, g["striker_radius_m"], fill=False, ec=color, alpha=0.65, lw=0.9)
        )
        limits.append(path)
    xy = np.concatenate(limits)
    ax.set(
        xlim=(xy[:, 0].min() - 0.055, xy[:, 0].max() + 0.07),
        ylim=(min(xy[:, 1].min(), -0.29) - 0.035, max(0.19, xy[:, 1].max() + 0.035)),
        xlabel="Distance along shelf (m)",
        ylabel="Height from shelf axis (m)",
        title="(a) A 15 mm change of route",
        aspect="equal",
    )
    ax.legend(fontsize=10, loc="upper right")

    keys = list(ARMS[::-1])
    for h, color, marker, offset in [
        ("1920", BLUE, "o", 0.10),
        ("3840", ORANGE, "s", -0.10),
    ]:
        metrics = data["rates"][h]["paths"]
        x = [metrics[k]["receiver_mm"] for k in keys]
        bx.scatter(
            x,
            np.arange(len(keys)) + offset,
            s=31,
            color=color,
            marker=marker,
            label=f"{h} Hz reference",
            zorder=3,
        )
    bx.set(
        yticks=range(len(keys)),
        yticklabels=["Routed", "Pooled", "Clock splice", "960 Hz", "480 Hz"],
        xlabel="Receiver path RMSE (mm)",
        xlim=(0, 11.5),
        ylim=(-1.15, 4.6),
        title="(b) The whole release",
    )
    bx.legend(
        loc="lower left", fontsize=9, ncol=2, columnspacing=0.7, handletextpad=0.25
    )

    names = ("clock_m_s", "phase_m_s", "frame_m_s")
    for src, label, color, marker in [
        ("face", "Face", BLUE, "o"),
        ("end", "Rounded end", GREEN, "s"),
    ]:
        y = [phase["rates"]["1920"][src]["means"][key] for key in names]
        cx.plot(range(3), y, color=color, marker=marker, label=label)
    archive = phase["parents"][-1]["rows"][0]
    cx.plot(
        range(3),
        [archive[key] for key in names],
        color=RUST,
        marker="^",
        linestyle="--",
        label="Archived miss",
    )
    cx.set(
        xticks=range(3),
        xticklabels=["Same\ntime", "Same time\nafter impact", "Also align\nthe normal"],
        ylabel="Striker velocity discrepancy (m/s)",
        ylim=(0, 0.34),
        xlim=(-0.12, 2.12),
        title="(c) Where the paths disagree",
    )
    cx.legend(loc="upper right", fontsize=9)
    for target in (ax, bx, cx):
        target.grid(True)
        target.set_axisbelow(True)
    save(fig, root, "shelf-routes")
    return {"figures": ["shelf-routes"]}
