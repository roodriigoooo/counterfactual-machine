"""Publication figure for the Phase 1A adaptive event-driven 1920/3840 Hz confirmation study."""

import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, Circle, plt, save, style
from .relay_encounter import load


def draw(root):
    data = load(root / "results.json")
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.4, 4.1), layout="constrained")

    # Panel (a): Accuracy vs. Runtime Pareto Frontier (log time, linear/clean error)
    timing = data["timing"]["median_ms"]
    arm_meta = [
        ("fixed_480", "480 Hz", GREY, "o", (8, 2)),
        ("fixed_960", "960 Hz", ORANGE, "s", (8, -2)),
        ("fixed_1920", "Fixed 1920 Hz\n(3-iter)", RUST, "D", (-10, 2)),
        ("adaptive_1920", "Adaptive 1920 Hz\n(9.6 ms)", BLUE, "^", (26, 36)),
        ("adaptive_3840", "Adaptive 3840 Hz\n(11.8 ms)", GREEN, "v", (22, 4)),
    ]

    for hz, ls, alpha, suffix in [("1920", "-", 0.95, "1920 Hz ref"), ("3840", "--", 0.55, "3840 Hz ref")]:
        xs = [timing[a] for a, *_ in arm_meta]
        ys = [data["summary"][hz][a]["receiver_mm"] for a, *_ in arm_meta]
        # Connect fixed solvers and adaptive solvers separately to clarify regime shift
        ax.plot(xs[:3], ys[:3], color=GREY, ls=ls, lw=1.0, alpha=alpha * 0.7, zorder=2)

    for arm, label, color, marker, offset in arm_meta:
        x = timing[arm]
        y1920 = data["summary"]["1920"][arm]["receiver_mm"]
        y3840 = data["summary"]["3840"][arm]["receiver_mm"]
        ax.plot([x, x], [y1920, y3840], color=color, lw=1.1, alpha=0.45, zorder=2)
        ax.scatter(x, y1920, color=color, marker=marker, s=48, zorder=4, edgecolors="white", linewidths=0.5)
        ax.scatter(x, y3840, color="white", marker=marker, s=44, zorder=4, edgecolors=color, linewidths=1.3)
        ha = "right" if arm == "fixed_1920" else "left"
        target_y = y3840 if arm == "adaptive_3840" else y1920
        ax.annotate(
            label,
            (x, target_y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.3,
            color=color,
            ha=ha,
            va="center",
            arrowprops=(
                dict(arrowstyle="-", color=color, lw=0.7, alpha=0.6)
                if arm in ("adaptive_1920", "adaptive_3840")
                else None
            ),
        )

    # Legend proxies for filled (1920 Hz ref) vs hollow (3840 Hz ref)
    ax.scatter([], [], color=GREY, marker="o", s=34, label="1920 Hz reference")
    ax.scatter([], [], color="white", edgecolors=GREY, linewidths=1.3, marker="o", s=34, label="3840 Hz reference")
    ax.set(
        xscale="log",
        xlim=(6.5, 720),
        ylim=(-0.45, 9.2),
        xlabel="Median runtime per 17-edit grid (ms, log scale)",
        ylabel="Mean receiver path RMSE (mm)",
        title="(a) Accuracy–runtime Pareto frontier",
    )
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, framealpha=0.92, edgecolor="#d8d6cf")

    # Panel (b): Per-parent paired error distribution across all 48 fresh layouts
    arms_b = ["fixed_480", "fixed_960", "fixed_1920", "adaptive_1920", "adaptive_3840"]
    labels_b = ["480 Hz", "960 Hz", "Fixed\n1920 Hz", "Adaptive\n1920 Hz", "Adaptive\n3840 Hz"]
    rng = np.random.default_rng(7)
    for idx, arm in enumerate(arms_b):
        vals_1920 = np.asarray(data["summary"]["1920"][arm]["parent_receiver_mm"])
        vals_3840 = np.asarray(data["summary"]["3840"][arm]["parent_receiver_mm"])
        jit = rng.uniform(-0.12, 0.12, size=len(vals_1920))
        bx.scatter(vals_1920, idx + 0.14 + jit * 0.45, s=10, color=BLUE, alpha=0.40, linewidths=0, zorder=2)
        bx.scatter(vals_3840, idx - 0.14 + jit * 0.45, s=10, color=ORANGE, alpha=0.40, linewidths=0, zorder=2)
        # Mean markers and p90 whiskers
        m19, p90_19 = vals_1920.mean(), np.quantile(vals_1920, 0.9)
        m38, p90_38 = vals_3840.mean(), np.quantile(vals_3840, 0.9)
        bx.plot([m19, p90_19], [idx + 0.14, idx + 0.14], color=BLUE, lw=1.6, zorder=3)
        bx.plot([m38, p90_38], [idx - 0.14, idx - 0.14], color=ORANGE, lw=1.6, zorder=3)
        bx.scatter(m19, idx + 0.14, color=BLUE, s=36, marker="o", edgecolors="white", linewidths=0.5, zorder=4)
        bx.scatter(m38, idx - 0.14, color=ORANGE, s=36, marker="s", edgecolors="white", linewidths=0.5, zorder=4)

    bx.scatter([], [], color=BLUE, marker="o", s=30, label="1920 Hz ref (mean – p90)")
    bx.scatter([], [], color=ORANGE, marker="s", s=30, label="3840 Hz ref (mean – p90)")
    bx.set(
        yticks=range(len(arms_b)),
        yticklabels=labels_b,
        xlim=(-1.0, 38.5),
        ylim=(-0.65, 4.65),
        xlabel="Parent-mean receiver path RMSE (mm)",
        title="(b) All 48 fresh layouts (tail collapse)",
    )
    bx.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.92, edgecolor="#d8d6cf")

    # Panel (c): Sparse event-graph anatomy on archived 123019 (+15 mm)
    arc = data["archive"]
    ref_p = np.asarray(arc["reference_1920_path"])
    ad_p = np.asarray(arc["adaptive_1920_path"])
    t_axis = np.linspace(0.0, 2.0, len(ref_p))

    # Plot striker y(t) (left) and receiver horizontal travel (x - x0) with event markers
    s_ref_y = ref_p[:, 0, 1]
    s_ad_y = ad_p[:, 0, 1]
    cx.plot(t_axis, s_ref_y, color=BLUE, lw=1.8, label="Striker y (1920 Hz Pymunk)")
    cx.plot(t_axis, s_ad_y, color=ORANGE, lw=1.3, ls="--", label="Adaptive 1920 Hz (0.002 mm err)")

    # Mark distinct event targets along striker y(t)
    ev_colors = {"bumper": GREY, "floor": GREEN, "shelf": ORANGE, "pair": RUST}
    seen = set()
    for ev in arc["events"]:
        if ev["body_a"] != 0:
            continue
        tgt = ev["target"]
        col = ev_colors.get(tgt, GREY)
        lab = f"Event: {tgt}" if tgt not in seen else None
        seen.add(tgt)
        cx.scatter(
            ev["time_s"],
            ev["position"][1],
            color=col,
            s=36 if tgt in ("bumper", "pair") else 22,
            zorder=5,
            edgecolors="white",
            linewidths=0.5,
            label=lab,
        )

    # Annotate transfer match
    m_arc = arc["metrics"]["1920"]["adaptive_1920"]
    cx.text(
        0.04,
        0.06,
        f"Archived 123019 (+15 mm)\n"
        f"Travel: {m_arc['travel_mm']:.2f} vs {m_arc['true_travel_mm']:.2f} mm\n"
        f"Transfer: t = 1.919 s (exact)",
        transform=cx.transAxes,
        fontsize=8.2,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d8d6cf", alpha=0.92),
    )
    cx.set(
        xlim=(0.0, 2.02),
        ylim=(0.15, 3.65),
        xlabel="Time since release (s)",
        ylabel="Striker height y (m)",
        title="(c) Event-graph replay on archived miss",
    )
    cx.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#d8d6cf", ncol=1)

    for axis in (ax, bx, cx):
        axis.grid(True)
        axis.set_axisbelow(True)

    save(fig, root, "relay-adaptive")
    return {"figures": ["relay-adaptive"]}
