"""Publication figure for Phase 2A: Counterfactual Abduction (Event-Graph GNN + Physics SNIS)."""

from matplotlib.patches import Patch
import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save, style
from .relay_encounter import load


def draw(root):
    data = load(root / "results.json")
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.8, 4.35), layout="constrained")

    # Panel (a): Counterfactual receiver path RMSE on 64 fresh test parents (edited futures u != 0)
    arms = ["prior_analytic", "map_opt", "gnn_amortized", "prior_is", "gnn_snis", "oracle_physics"]
    labels = [
        "Prior\nanalytic",
        "MAP opt.\n(24 evals)",
        "Event-GNN\n(0 evals)",
        "Prior IS\n(24 evals)",
        "GNN+SNIS\n(24 evals)",
        "Oracle\nphysics",
    ]
    colors = [GREY, ORANGE, BLUE, "#7b8a97", GREEN, "#333333"]
    y_pos = np.arange(len(arms))

    for i, (arm, col) in enumerate(zip(arms, colors, strict=True)):
        s = data["test"][arm]
        r19 = s["receiver_mm_1920"]
        r38 = s["receiver_mm_3840"]
        ax.barh(i + 0.14, r19, height=0.26, color=col, alpha=0.88, zorder=3)
        ax.barh(i - 0.14, r38, height=0.26, color=col, alpha=0.36, edgecolor=col, lw=0.8, zorder=3)
        right = max(r19, r38)
        if "gnn" in arm:
            seeds = s["seed_receiver_mm_1920"]
            ax.scatter(seeds, np.full(len(seeds), i + 0.14), color="white", edgecolors="#222222", s=18, lw=0.85, zorder=5)
            right = max(right, max(seeds))
        ax.text(right + 1.8, i, f"{r19:.1f} mm", va="center", ha="left", fontsize=8.3, color="#222222")

    ax.legend(
        handles=[
            Patch(facecolor=GREY, alpha=0.88, label="1920 Hz ref (o = 3 seeds)"),
            Patch(facecolor=GREY, alpha=0.36, edgecolor=GREY, lw=0.8, label="3840 Hz ref"),
        ],
        loc="lower right",
        fontsize=7.8,
        frameon=True,
        framealpha=0.94,
        edgecolor="#d8d6cf",
    )
    ax.set(
        yticks=y_pos,
        yticklabels=labels,
        xlim=(0, 96),
        ylim=(-0.6, len(arms) - 0.35),
        xlabel="Counterfactual receiver path RMSE on edited futures (mm)",
        title="(a) Held-out counterfactual accuracy (n = 64)",
    )
    ax.invert_yaxis()

    # Panel (b): Gallery counterfactual landscape on one identifiable test parent
    g = data["gallery"]
    if g is not None:
        grid = np.asarray(g["grid_mm"])
        y_true = np.asarray(g["true_travel_mm"])
        y_prior = np.asarray(g["prior_travel_mm"])
        y_map = np.asarray(g["map_travel_mm"])
        y_snis = np.asarray(g["snis_travel_mm"])
        sd_snis = np.asarray(g["snis_sd_mm"])

        bx.fill_between(
            grid,
            np.maximum(0.0, y_snis - sd_snis),
            y_snis + sd_snis,
            color=GREEN,
            alpha=0.18,
            zorder=1,
            label="GNN+SNIS +/- 1 SD",
        )
        bx.plot(grid, y_true, color="#1f2328", lw=2.0, marker="o", ms=3.0, zorder=4, label="True hidden physics")
        bx.plot(grid, y_snis, color=GREEN, lw=1.6, ls="--", zorder=3, label="GNN+SNIS (24 evals)")
        bx.plot(grid, y_map, color=ORANGE, lw=1.2, ls="-.", alpha=0.85, zorder=2, label="MAP opt. (24 evals)")
        bx.plot(grid, y_prior, color=GREY, lw=1.2, ls=":", alpha=0.85, zorder=2, label="Prior analytic")
        bx.axhline(350.0, color=RUST, lw=0.9, ls="--", alpha=0.65)
        tp = g["true_params"]
        st = g["snis_theta"]
        bx.text(
            0.03,
            0.97,
            f"True (m, e, mu) = ({tp[0]:.2f}, {tp[1]:.2f}, {tp[2]:.2f})\n"
            f"GNN+SNIS = ({st[0]:.2f}, {st[1]:.2f}, {st[2]:.2f})",
            transform=bx.transAxes,
            fontsize=7.5,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d8d6cf", alpha=0.94),
        )
        ymax = max(y_true.max(), y_prior.max(), y_snis.max(), y_map.max(), 450.0) * 1.28
        bx.set(
            xlim=(grid.min() - 6, grid.max() + 6),
            ylim=(-80, ymax),
            xlabel="Counterfactual bumper shift u (mm)",
            ylabel="Receiver travel (mm)",
            title=f"(b) Parent {g['parent']}: counterfactual landscape",
        )
        bx.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#d8d6cf")

    # Panel (c): Fresh 64-parent one-verification decisions (51 initially failing, risk-aware rule)
    dec = data["decisions"]
    d_arms = ["prior_analytic", "map_opt", "prior_is", "gnn_amortized", "gnn_snis", "oracle_physics"]
    d_labels = ["Prior", "MAP\n(24)", "Prior IS\n(24)", "GNN\n(0)", "GNN+\nSNIS", "Oracle"]
    x = np.arange(len(d_arms))
    a10 = [dec["risk_aware"][a]["all10_robust"] for a in d_arms]
    c_only = [dec["risk_aware"][a]["center_verified"] - dec["risk_aware"][a]["all10_robust"] for a in d_arms]
    fail_c = [dec["risk_aware"][a]["false_center"] for a in d_arms]

    cx.bar(x, a10, width=0.58, color=GREEN, alpha=0.9, label="All-10 robust", zorder=3)
    cx.bar(x, c_only, bottom=a10, width=0.58, color=BLUE, alpha=0.65, label="Center OK only", zorder=3)
    bot2 = [u + v for u, v in zip(a10, c_only, strict=True)]
    cx.bar(x, fail_c, bottom=bot2, width=0.58, color=RUST, alpha=0.88, label="Center failed", zorder=3)
    cx.axhline(dec["oracle_center_solvable"], color=GREY, ls="--", lw=1.0, label=f"Solvable ({dec['oracle_center_solvable']}/51)")

    for xi, (r10, co, fc) in enumerate(zip(a10, c_only, fail_c, strict=True)):
        tot = r10 + co + fc
        cok = r10 + co
        cx.text(xi, tot + 0.35, f"{cok}/{tot}", ha="center", va="bottom", fontsize=8.3, color="#222222")

    cx.set(
        xticks=x,
        xticklabels=d_labels,
        ylim=(0, 19.6),
        ylabel="Proposals on 51 failing parents (risk-aware)",
        title="(c) One-verification counterfactual decisions",
    )
    cx.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#d8d6cf")

    for axis in (ax, bx, cx):
        axis.grid(True)
        axis.set_axisbelow(True)

    save(fig, root, "counterfactual-abduction")
    return {"figures": ["counterfactual-abduction"]}
