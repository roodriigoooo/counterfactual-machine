"""Publication figure for the Phase 1B edit-manifold CRF & multi-branch conformal study."""

import numpy as np

from .edit_manifold import ARMS
from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save, style
from .relay_encounter import load


def draw(root):
    data = load(root / "results.json")
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.4, 4.1), layout="constrained")

    # Panel (a): Whole-parent coverage & median width stability across two n=64 calibration draws
    labels = ["Unimodal\nconst", "Unimodal\nslope", "Heuristic\nmulti-br.", "CRF\nmulti-br."]
    colors = [GREY, ORANGE, GREEN, BLUE]
    y_pos = np.arange(len(ARMS))

    for i, (arm, col) in enumerate(zip(ARMS, colors, strict=True)):
        ca = data["conformal"][arm]["calibration_a"]
        cb = data["conformal"][arm]["calibration_b"]
        wa, wb = ca["median_width_mm"], cb["median_width_mm"]
        ax.plot([wa, wb], [i, i], color=col, lw=2.0, alpha=0.65, zorder=2)
        ax.scatter(wa, i, color=col, marker="o", s=46, edgecolors="white", linewidths=0.5, zorder=4)
        ax.scatter(wb, i, color="white", edgecolors=col, linewidths=1.5, marker="s", s=42, zorder=4)
        cov_txt = f"{ca['covered_parents']}/{cb['covered_parents']} of 64"
        ax.annotate(
            cov_txt,
            (max(wa, wb), i),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=8.2,
            color="#333333",
            va="center",
        )

    ax.scatter([], [], color=GREY, marker="o", s=34, label="Cal A (n = 64)")
    ax.scatter([], [], color="white", edgecolors=GREY, linewidths=1.4, marker="s", s=34, label="Cal B (n = 64)")
    ax.set(
        yticks=y_pos,
        yticklabels=labels,
        xlim=(0, 1020),
        ylim=(-0.6, 3.65),
        xlabel="Median conformal set width (mm) · labels show test coverage",
        title="(a) Stability across n = 64 calibration draws",
    )
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.92, edgecolor="#d8d6cf")

    # Panel (b): Unsmoothed test-parent landscape with real +/-5 mm x 2-rate scatter & conformal sets
    g = data["gallery"]
    if g is not None:
        grid = np.asarray(g["grid_mm"])
        t19 = np.asarray(g["travel_1920_mm"])
        targets = np.asarray(g["targets_mm"])  # (17, 10)
        # Plot all 10 true realizations per edit
        for i, u in enumerate(grid):
            bx.scatter(
                np.full(targets.shape[1], u),
                targets[i],
                s=11,
                color="#222222",
                alpha=0.55,
                linewidths=0,
                zorder=4,
                label="Realized (+/-5 mm, 2 clocks)" if i == 0 else None,
            )
            # Draw CRF conformal set intervals (clipped visually to 1600 mm for legibility)
            for k, (lo, hi) in enumerate(g["crf_sets_mm"][i]):
                lo_c, hi_c = max(0.0, lo), min(1600.0, hi)
                bx.plot(
                    [u - 1.5, u - 1.5],
                    [lo_c, hi_c],
                    color=BLUE,
                    lw=2.6,
                    alpha=0.72,
                    zorder=2,
                    label="CRF multi-branch set" if (i == 0 and k == 0) else None,
                )
        bx.plot(grid, t19, color=RUST, lw=1.2, ls="--", zorder=3, label="Adaptive 1920 Hz center")
        bx.axhline(350.0, color=GREEN, lw=1.0, ls=":", zorder=1, label="Goal (350 mm)")
        bx.set(
            xlim=(grid.min() - 8, grid.max() + 8),
            ylim=(-40, 1650),
            xlabel="Bumper shift u (mm)",
            ylabel="Receiver travel (mm)",
            title=f"(b) Parent {g['parent']}: unsmoothed cliff & sets",
        )
        bx.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#d8d6cf")

    # Panel (c): 48 fresh decision parents — robust repairs vs false-robust failures
    dec = data["decisions"]
    dec_arms = ("nominal_1920", *ARMS)
    dec_labels = ["Nominal\n1920 Hz", "Unimodal\nconst", "Unimodal\nslope", "Heuristic\nmulti-br.", "CRF\nmulti-br."]
    x = np.arange(len(dec_arms))
    ok = [dec["arms"][a]["all10_robust"] for a in dec_arms]
    bad = [dec["arms"][a]["false_robust"] for a in dec_arms]

    cx.bar(x, ok, width=0.56, color=GREEN, alpha=0.88, label="All-10 robust repair", zorder=3)
    cx.bar(x, bad, bottom=ok, width=0.56, color=RUST, alpha=0.88, label="Center OK, fails +/-5 mm or 3840 Hz", zorder=3)
    cx.axhline(dec["oracle_all10_solvable"], color=GREY, ls="--", lw=1.1, label=f"Oracle solvable ({dec['oracle_all10_solvable']}/35 failing)")
    for xi, (o, b) in enumerate(zip(ok, bad, strict=True)):
        tot = o + b
        txt = f"{o}/{tot}" if tot else "0/0"
        cx.text(xi, tot + 0.25, txt, ha="center", va="bottom", fontsize=8.5, color="#222222")
    cx.set(
        xticks=x,
        xticklabels=dec_labels,
        ylim=(0, max(10.8, dec["oracle_all10_solvable"] + 4.5)),
        ylabel="Decision count (35 initially failing parents)",
        title="(c) One-verification robust decisions",
    )
    cx.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92, edgecolor="#d8d6cf")

    for axis in (ax, bx, cx):
        axis.grid(True)
        axis.set_axisbelow(True)

    save(fig, root, "bifurcation-conformal")
    return {"figures": ["bifurcation-conformal"]}
