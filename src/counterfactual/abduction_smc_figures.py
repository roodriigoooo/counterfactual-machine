"""Publication figures for Phase 2B (Tempered MIS-SMC) and Phase 2C (Active 1-Probe EIG Abduction)."""

from matplotlib.patches import Patch
import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save, style
from .relay_encounter import load


def _draw_smc(data, root):
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15.0, 4.45), layout="constrained")

    # Panel (a): Passive 1-drop counterfactual accuracy (64 fresh test parents)
    arms = ["prior_analytic", "map_opt", "gnn_amortized", "prior_is", "prior_smc", "gnn_smc", "oracle_physics"]
    labels = [
        "Prior\nanalytic",
        "MAP opt.\n(24)",
        "Event-GNN\n(0)",
        "Prior IS\n(24)",
        "Prior SMC\n(12+12)",
        "GNN+SMC\n(12+12)",
        "Oracle\nphysics",
    ]
    colors = [GREY, ORANGE, BLUE, "#8a99a8", "#5b7c99", GREEN, "#333333"]
    y_pos = np.arange(len(arms))

    for i, (arm, col) in enumerate(zip(arms, colors, strict=True)):
        s = data["passive_test"][arm]
        r19 = s["receiver_mm_1920"]
        r38 = s["receiver_mm_3840"]
        ax.barh(i + 0.14, r19, height=0.25, color=col, alpha=0.88, zorder=3)
        ax.barh(i - 0.14, r38, height=0.25, color=col, alpha=0.36, edgecolor=col, lw=0.8, zorder=3)
        right = max(r19, r38)
        if "gnn" in arm:
            seeds = s["seed_receiver_mm_1920"]
            ax.scatter(seeds, np.full(len(seeds), i + 0.14), color="white", edgecolors="#222222", s=16, lw=0.8, zorder=5)
            right = max(right, max(seeds))
        ess = s["median_ess"]
        tag = f"{r19:.1f} mm" if arm in ("prior_analytic", "map_opt", "oracle_physics") else f"{r19:.1f} mm (ESS {ess:.1f})"
        ax.text(right + 1.5, i, tag, va="center", ha="left", fontsize=7.6, color="#222222")

    ax.legend(
        handles=[
            Patch(facecolor=GREY, alpha=0.88, label="1920 Hz ref (o = 3 seeds)"),
            Patch(facecolor=GREY, alpha=0.36, edgecolor=GREY, lw=0.8, label="3840 Hz ref"),
        ],
        loc="lower right",
        fontsize=7.5,
        frameon=True,
        framealpha=0.94,
        edgecolor="#d8d6cf",
    )
    xmax_a = max(data["passive_test"][a]["receiver_mm_1920"] for a in arms) + 34.0
    ax.set(
        yticks=y_pos,
        yticklabels=labels,
        xlim=(0, xmax_a),
        ylim=(-0.6, len(arms) - 0.35),
        xlabel="Counterfactual receiver path RMSE on edited futures (mm)",
        title="(a) Passive 1-drop counterfactual accuracy (n = 64)",
    )
    ax.invert_yaxis()

    # Panel (b): Whole-parent simultaneous conformal median width (log scale) + empirical coverage
    c_arms = ["prior_analytic", "map_opt", "prior_is", "prior_smc", "gnn_amortized", "gnn_smc"]
    c_labels = ["Prior", "MAP\n(24)", "Prior\nIS", "Prior\nSMC", "GNN\n(0)", "GNN+\nSMC"]
    c_cols = [GREY, ORANGE, "#8a99a8", "#5b7c99", BLUE, GREEN]
    x_b = np.arange(len(c_arms))
    widths = [max(1.0, data["passive_test"][a]["conformal"]["median_width_mm"]) for a in c_arms]
    covs = [data["passive_test"][a]["conformal"]["coverage"] * 100.0 for a in c_arms]

    bx.bar(x_b, widths, width=0.58, color=c_cols, alpha=0.88, zorder=3)
    bx.set_yscale("log")
    for xi, (w_mm, cov) in enumerate(zip(widths, covs, strict=True)):
        bx.text(xi, w_mm * 1.18, f"{w_mm:.0f} mm\n({cov:.0f}%)", ha="center", va="bottom", fontsize=7.4, color="#222222")

    bx.set(
        xticks=x_b,
        xticklabels=c_labels,
        ylim=(30, max(widths) * 3.8),
        ylabel="Simultaneous conformal median width (mm, log)",
        title="(b) Whole-parent conformal bands (90% target)",
    )

    # Panel (c): Fresh 64-parent one-verification risk-aware decisions (passive arms)
    dec = data["decisions"]
    d_arms = ["prior_analytic", "map_opt", "prior_is", "prior_smc", "gnn_amortized", "gnn_smc", "oracle_physics"]
    d_labels = ["Prior", "MAP", "Prior\nIS", "Prior\nSMC", "GNN", "GNN+\nSMC", "Oracle"]
    x_c = np.arange(len(d_arms))
    a10 = [dec["risk_aware"][a]["all10_robust"] for a in d_arms]
    c_only = [max(0.0, dec["risk_aware"][a]["center_verified"] - dec["risk_aware"][a]["all10_robust"]) for a in d_arms]
    fail_c = [dec["risk_aware"][a]["false_center"] for a in d_arms]

    cx.bar(x_c, a10, width=0.58, color=GREEN, alpha=0.90, label="All-10 robust", zorder=3)
    cx.bar(x_c, c_only, bottom=a10, width=0.58, color=BLUE, alpha=0.65, label="Center OK only", zorder=3)
    bot2 = [u + v for u, v in zip(a10, c_only, strict=True)]
    cx.bar(x_c, fail_c, bottom=bot2, width=0.58, color=RUST, alpha=0.88, label="Center failed", zorder=3)
    cx.axhline(dec["oracle_center_solvable"], color=GREY, ls="--", lw=1.0, label=f"Solvable ({dec['oracle_center_solvable']}/{dec['initially_failing']})")

    top_c = max(dec["oracle_center_solvable"], max(u + v + w for u, v, w in zip(a10, c_only, fail_c, strict=True)))
    for xi, (r10, co, fc) in enumerate(zip(a10, c_only, fail_c, strict=True)):
        tot = r10 + co + fc
        cok = r10 + co
        cx.text(xi, tot + 0.35, f"{cok:.1f}/{tot:.1f}" if (tot % 1 != 0 or cok % 1 != 0) else f"{int(cok)}/{int(tot)}", ha="center", va="bottom", fontsize=7.5, color="#222222")

    cx.set(
        xticks=x_c,
        xticklabels=d_labels,
        ylim=(0, top_c * 1.48 + 1.5),
        ylabel=f"Proposals on {dec['initially_failing']} failing parents (risk-aware)",
        title="(c) Passive 1-verify counterfactual decisions",
    )
    cx.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True, framealpha=0.94, edgecolor="#d8d6cf")

    for axis in (ax, bx, cx):
        axis.grid(True)
        axis.set_axisbelow(True)

    save(fig, root, "abduction-smc")


def _draw_active(data, root):
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15.0, 4.45), layout="constrained")

    # Panel (a): Strictly held-out counterfactual RMSE (Passive -> 1-Probe Active)
    entries = [
        ("Prior SMC\n(passive)", data["passive_test"]["prior_smc"], "#5b7c99", False),
        ("GNN+SMC\n(passive)", data["passive_test"]["gnn_smc"], BLUE, True),
        ("Random\n1-probe", data["active_test_heldout_edits"]["random_probe"], ORANGE, True),
        ("Prior-EIG\n1-probe", data["active_test_heldout_edits"]["prior_eig_probe"], "#8a99a8", False),
        ("GNN-EIG\n1-probe", data["active_test_heldout_edits"]["gnn_eig_probe"], GREEN, True),
    ]
    y_pos = np.arange(len(entries))
    for i, (_, s, col, has_seeds) in enumerate(entries):
        r19 = s["receiver_mm_1920"]
        r38 = s["receiver_mm_3840"]
        ax.barh(i + 0.14, r19, height=0.25, color=col, alpha=0.88, zorder=3)
        ax.barh(i - 0.14, r38, height=0.25, color=col, alpha=0.36, edgecolor=col, lw=0.8, zorder=3)
        right = max(r19, r38)
        if has_seeds:
            seeds = s["seed_receiver_mm_1920"]
            ax.scatter(seeds, np.full(len(seeds), i + 0.14), color="white", edgecolors="#222222", s=16, lw=0.8, zorder=5)
            right = max(right, max(seeds))
        touch = s.get("probe_touch_rate_untouched")
        tag = f"{r19:.1f} mm" if touch is None else f"{r19:.1f} mm ({touch * 100:.0f}% hit)"
        ax.text(right + 1.1, i, tag, va="center", ha="left", fontsize=7.8, color="#222222")

    ax.legend(
        handles=[
            Patch(facecolor=GREY, alpha=0.88, label="1920 Hz ref (o = 3 seeds)"),
            Patch(facecolor=GREY, alpha=0.36, edgecolor=GREY, lw=0.8, label="3840 Hz ref"),
        ],
        loc="lower right",
        fontsize=7.5,
        frameon=True,
        framealpha=0.94,
        edgecolor="#d8d6cf",
    )
    xmax_a = max(e[1]["receiver_mm_1920"] for e in entries) + 33.0
    ax.set(
        yticks=y_pos,
        yticklabels=[e[0] for e in entries],
        xlim=(0, xmax_a),
        ylim=(-0.6, len(entries) - 0.15),
        xlabel="Held-out counterfactual recv RMSE (u != 0, u_probe) (mm)",
        title="(a) Active 1-probe counterfactual accuracy",
    )
    ax.invert_yaxis()

    # Panel (b): Parameter MAE on u=0 untouched parents (proving causal mass recovery!)
    n_un = data["passive_test"]["gnn_smc"]["untouched_count"]
    p_names = ["mass", "e_scale", "mu_scale"]
    p_labels = ["Receiver mass\n(kg)", "Restitution\nscale", "Friction\nscale"]
    b_arms = [
        ("GNN+SMC (passive)", data["passive_test"]["gnn_smc"]["param_mae_untouched"], BLUE),
        ("Random 1-probe", data["active_test_heldout_edits"]["random_probe"]["param_mae_untouched"], ORANGE),
        ("Prior-EIG 1-probe", data["active_test_heldout_edits"]["prior_eig_probe"]["param_mae_untouched"], "#8a99a8"),
        ("GNN-EIG 1-probe", data["active_test_heldout_edits"]["gnn_eig_probe"]["param_mae_untouched"], GREEN),
    ]
    x_p = np.arange(len(p_names))
    bw = 0.19
    for j, (lbl, d_mae, col) in enumerate(b_arms):
        vals = [d_mae[k] for k in p_names]
        offs = x_p + (j - 1.5) * bw
        bx.bar(offs, vals, width=bw, color=col, alpha=0.88, label=lbl, zorder=3)
        for xo, v in zip(offs, vals, strict=True):
            bx.text(xo, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, color="#222222")

    bx.set(
        xticks=x_p,
        xticklabels=p_labels,
        ylim=(0, 0.85),
        ylabel="Mean absolute parameter error (MAE)",
        title=f"(b) Identifiability on u=0 untouched parents (n = {n_un})",
    )
    bx.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#d8d6cf")

    # Panel (c): Gallery parent where u=0 missed receiver, showing EIG probe & posterior sharpening
    g = data["gallery"]
    if g is not None:
        grid = np.asarray(g["grid_mm"])
        y_true = np.asarray(g["true_travel_mm"])
        y_pass = np.asarray(g["passive_travel_mm"])
        sd_pass = np.asarray(g["passive_sd_mm"])
        y_act = np.asarray(g["active_travel_mm"])
        sd_act = np.asarray(g["active_sd_mm"])
        u_pr = g["u_probe_mm"]

        cx.fill_between(grid, np.maximum(0.0, y_pass - sd_pass), y_pass + sd_pass, color=BLUE, alpha=0.14, zorder=1)
        cx.fill_between(grid, np.maximum(0.0, y_act - sd_act), y_act + sd_act, color=GREEN, alpha=0.22, zorder=2)
        cx.plot(grid, y_true, color="#1f2328", lw=2.0, marker="o", ms=2.8, zorder=5, label="True hidden physics")
        cx.plot(grid, y_pass, color=BLUE, lw=1.4, ls=":", zorder=3, label=f"Passive GNN+SMC ({g['passive_rmse_mm']:.0f} mm)")
        cx.plot(grid, y_act, color=GREEN, lw=1.7, ls="--", zorder=4, label=f"GNN-EIG 1-probe ({g['active_rmse_mm']:.0f} mm)")
        cx.axvline(u_pr, color=RUST, lw=1.3, ls="-.", alpha=0.85, label=f"EIG probe u = {u_pr:+.0f} mm")

        tp = g["true_params"]
        pt = g["passive_theta"]
        at = g["active_theta"]
        cx.text(
            0.03,
            0.97,
            f"True m={tp[0]:.2f}, e={tp[1]:.2f}, mu={tp[2]:.2f}\n"
            f"Pass m={pt[0]:.2f} -> Act m={at[0]:.2f}",
            transform=cx.transAxes,
            fontsize=7.3,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d8d6cf", alpha=0.94),
        )
        ymax = max(y_true.max(), (y_pass + sd_pass).max(), (y_act + sd_act).max(), 450.0) * 1.28
        cx.set(
            xlim=(grid.min() - 6, grid.max() + 6),
            ylim=(-80, ymax),
            xlabel="Counterfactual bumper shift u (mm)",
            ylabel="Receiver travel (mm)",
            title=f"(c) Parent {g['parent']}: active mass discovery",
        )
        cx.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.94, edgecolor="#d8d6cf")

    for axis in (ax, bx, cx):
        axis.grid(True)
        axis.set_axisbelow(True)

    save(fig, root, "abduction-active-probe")


def draw(root):
    data = load(root / "results.json")
    _draw_smc(data, root)
    _draw_active(data, root)
    return {"figures": ["abduction-smc", "abduction-active-probe"]}
