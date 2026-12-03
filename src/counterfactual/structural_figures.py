"""Publication-grade figures for Phase 3: Structural Generalization, sqrt(M) Tempering, & Zero-Shot OOD Gallery."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save, style

PURPLE = "#7a6399"
SLATE = "#5b7c99"
TEAL = "#3c887e"
BODY_COLORS = [BLUE, RUST, GREEN, ORANGE, PURPLE, "#444444"]


def _load(root: Path) -> dict:
    return json.loads((root / "results.json").read_text())


def _draw_generalization(data, root):
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    counts = sorted(map(int, data["by_n"]))
    ax.axvspan(3.5, counts[-1] + 0.2, color="#f6f3ed", zorder=0)
    curves = [
        ("passive", "prior_is", GREY, ":", "x", "Prior importance sampling"),
        ("passive", "prior_smc", SLATE, "--", "^", "Prior + SMC"),
        ("passive", "gnn_smc", GREEN, "-.", "s", "Graph + SMC"),
        ("passive", "gnn_amortized", BLUE, "-", "o", "Graph alone"),
        ("active", "gnn_eig_probe", RUST, ":", "D", "Graph + SMC + probe"),
    ]
    for group, arm, color, ls, marker, label in curves:
        values = [data["by_n"][str(n)][group][arm]["all_rmse_mm"] for n in counts]
        ax.plot(counts, values, color=color, ls=ls, marker=marker, label=label)
    ax.set(
        xlabel="Disks in test scene",
        ylabel="All-body path RMSE (mm)",
        xticks=counts,
        xlim=(1.8, counts[-1] + 0.2),
        title="(a) Training used two and three disks",
    )
    ax.legend(fontsize=9)
    contrasts = data["contrasts"][f"zero_shot_ood_4_{counts[-1]}"]
    comparisons = [
        ("gnn_amortized_vs_prior_smc", "Graph alone vs prior SMC"),
        ("gnn_smc_vs_prior_smc", "Graph SMC vs prior SMC"),
        ("gnn_smc_vs_prior_is", "Graph SMC vs prior IS"),
        ("gnn_eig_vs_passive_gnn_smc", "Probe vs passive graph SMC"),
        ("gnn_eig_vs_random_probe", "Variance vs random probe"),
    ]
    bx.axvline(0, color=GREY, lw=1, ls=":")
    for y, (key, label) in enumerate(comparisons):
        v = contrasts[key]
        color = [BLUE, GREEN, GREEN, RUST, RUST][y]
        bx.plot(v["ci95"], [y, y], color=color, lw=2)
        bx.plot(v["mean"], y, marker="o", color=color)
    bx.set(
        yticks=range(len(comparisons)),
        yticklabels=[v for _, v in comparisons],
        ylim=(len(comparisons) - 0.3, -0.7),
        xlabel="Paired RMSE difference (mm; left favors first)",
        title=f"(b) Held-out sizes: 4–{counts[-1]} disks",
    )
    for axis in (ax, bx):
        axis.grid(axis="x" if axis is bx else "y")
    save(fig, root, "structural-generalization")


def _draw_active_tempering(data, root):
    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.6, 3.9), layout="constrained")
    counts = sorted(map(int, data["by_n"]))
    for grp, arm, col, line, marker, label in [
        ("passive", "gnn_smc", BLUE, ":", "s", "One drop"),
        ("active", "gnn_eig_unscaled_tau", ORANGE, "--", "^", "Two, fixed temperature"),
        ("active", "gnn_eig_probe", GREEN, "-", "o", r"Two, $\sqrt{2}$ scaling"),
    ]:
        ax.plot(
            counts,
            [data["by_n"][str(n)][grp][arm]["ess"] for n in counts],
            color=col,
            ls=line,
            marker=marker,
            label=label,
        )
    target = data["config"]["target_ess_min"]
    ax.axhline(target, color=GREY, ls=":", label=f"Validation target {target:g}")
    ax.set(
        xticks=counts,
        xlabel="Disks in test scene",
        ylabel="Median ESS, averaged over seeds",
        title="(a) Particle concentration",
    )
    ax.legend(fontsize=8)
    for grp, arm, col, marker, label in [
        ("passive", "prior_smc", SLATE, "^", "Prior SMC"),
        ("passive", "gnn_smc", GREEN, "s", "Graph SMC"),
        ("active", "gnn_eig_probe", RUST, "o", "Graph SMC + probe"),
    ]:
        bx.plot(
            counts,
            [data["by_n"][str(n)][grp][arm]["conf_covered"] * 100 for n in counts],
            marker=marker,
            color=col,
            label=label,
        )
    bx.axhline(100 * (1 - data["config"]["conformal_alpha"]), ls=":", color=GREY)
    bx.set(
        xticks=counts,
        xlabel="Disks in test scene",
        ylabel="Parents covered (%)",
        ylim=(0, 105),
        title="(b) Displacement coverage",
    )
    bx.legend(fontsize=8)
    for rate, col, mk in ((1920, BLUE, "o"), (3840, RUST, "^")):
        for stat, line in (("med", "-"), ("p95", "--")):
            vals = [
                data["engine_audit"][str(n)][f"{stat}_rmse_{rate}_mm"] for n in counts
            ]
            cx.plot(
                counts, vals, color=col, ls=line, marker=mk, label=f"{rate} Hz, {stat}"
            )
    cx.axhline(1, ls=":", color=GREY)
    cx.set(
        xticks=counts,
        yscale="log",
        xlabel="Disks in test scene",
        ylabel="Path RMSE vs Pymunk (mm)",
        title="(c) Solver error and its tail",
    )
    cx.legend(fontsize=8, ncol=2)
    for axis in (ax, bx, cx):
        axis.grid(axis="y")
    save(fig, root, "structural-active-tempering")


def _draw_scene_bg(ax, gal, menu_index=0):
    from .world_engine import (
        BodyMaterial,
        StaticDisk,
        StaticSegment,
        WorldSpec,
        apply_intervention,
    )
    from .world_scenarios import build_intervention_menu

    material = BodyMaterial(0, 0)
    scene = WorldSpec(
        (),
        tuple(
            StaticDisk(b["id"], tuple(b["pos"]), b["r"], material)
            for b in gal["bumpers"]
        ),
        tuple(
            StaticSegment(s["id"], tuple(s["a"]), tuple(s["b"]), s["r"], material)
            for s in gal["segments"]
        ),
        direction=gal["direction"],
    )
    edit = build_intervention_menu(scene)[menu_index]
    if edit.label != gal["menu_labels"][menu_index]:
        raise ValueError("Recorded gallery menu differs from the scene renderer")
    # Launch edits change initial body velocity, not the static background.
    if edit.kind in ("bumper_xy", "segment_pose"):
        scene = apply_intervention(scene, edit)
    for seg in scene.segments:
        ax.plot([seg.a[0], seg.b[0]], [seg.a[1], seg.b[1]], color=GREY, lw=2, zorder=2)
    for bmp in scene.bumpers:
        ax.add_patch(
            Circle(
                bmp.position,
                bmp.radius,
                facecolor="#e5e2dc",
                edgecolor="#555555",
                lw=1,
                zorder=3,
            )
        )


def _draw_ood_gallery(data: dict, root: Path):
    galleries = data.get("galleries", {})
    if not galleries:
        return
    # Prefer N=5 showcase if available, else N=4
    gal = (
        galleries.get("ood_n5")
        or galleries.get("ood_n4")
        or next(iter(galleries.values()))
    )
    n = int(gal["n_bodies"])

    style()
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15.4, 4.7), layout="constrained")

    base_obs = np.asarray(gal["base_obs_xy"])
    base_gt = np.asarray(gal["base_gt_xy"])
    probe_gt = np.asarray(gal["probe_gt_xy"])
    eval_gt = np.asarray(gal["eval_gt_xy"])
    eval_pass = np.asarray(gal["eval_passive_xy"])
    eval_act = np.asarray(gal["eval_active_xy"])
    radii = gal["radii"]

    # --- Panel (a): Passive observation (u = 0) on Zero-Shot OOD N-body world ---
    _draw_scene_bg(ax, gal)
    for i in range(n):
        col = BODY_COLORS[i % len(BODY_COLORS)]
        ax.plot(
            base_gt[:, i, 0],
            base_gt[:, i, 1],
            color=col,
            lw=1.9,
            alpha=0.88,
            label=f"Body {i}" + (" (striker)" if i == 0 else ""),
            zorder=4,
        )
        ax.scatter(
            base_obs[::3, i, 0],
            base_obs[::3, i, 1],
            color=col,
            s=8,
            alpha=0.45,
            zorder=3,
        )
        ax.add_patch(
            Circle(
                base_gt[0, i],
                radii[i],
                facecolor=col,
                edgecolor="#222222",
                lw=0.8,
                alpha=0.85,
                zorder=5,
            )
        )

    fig.suptitle(
        f"Selected example · scene {gal['seed']} · chosen for discovery and error reduction",
        fontsize=12,
    )

    ax.set(
        xlim=(-0.95, 0.95),
        ylim=(-0.05, 1.15),
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
        title=f"(a) Original drop · {n} disks",
    )
    ax.legend(
        loc="upper right",
        fontsize=6.9,
        frameon=True,
        framealpha=0.92,
        edgecolor="#d8d6cf",
        ncol=2,
    )

    # --- Panel (b): Multi-DOF Active EIG Probe Discovery ---
    _draw_scene_bg(bx, gal, gal["probe_idx"])
    for i in range(n):
        col = BODY_COLORS[i % len(BODY_COLORS)]
        bx.plot(
            probe_gt[:, i, 0],
            probe_gt[:, i, 1],
            color=col,
            lw=2.0,
            alpha=0.92,
            zorder=4,
        )
        bx.add_patch(
            Circle(
                probe_gt[0, i],
                radii[i],
                facecolor=col,
                edgecolor="#222222",
                lw=0.8,
                alpha=0.75,
                zorder=5,
            )
        )
        bx.add_patch(
            Circle(
                probe_gt[-1, i],
                radii[i] * 0.72,
                facecolor="none",
                edgecolor=col,
                lw=1.2,
                ls="--",
                zorder=5,
            )
        )

    bx.set(
        xlim=(-0.95, 0.95),
        ylim=(-0.05, 1.15),
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
        title=f"(b) Probe · {gal['probe_label']}",
    )

    # --- Panel (c): Strictly Held-Out Unseen Multi-DOF Edit Forecast ---
    _draw_scene_bg(cx, gal, gal["eval_idx"])
    for i in range(n):
        col = BODY_COLORS[i % len(BODY_COLORS)]
        cx.plot(
            eval_gt[:, i, 0],
            eval_gt[:, i, 1],
            color=col,
            lw=2.2,
            ls="-",
            alpha=0.92,
            zorder=4,
        )
        cx.plot(
            eval_pass[:, i, 0],
            eval_pass[:, i, 1],
            color=col,
            lw=1.3,
            ls=":",
            alpha=0.70,
            zorder=3,
        )
        cx.plot(
            eval_act[:, i, 0],
            eval_act[:, i, 1],
            color=col,
            lw=1.6,
            ls="--",
            alpha=0.95,
            zorder=5,
        )
        cx.add_patch(
            Circle(
                eval_gt[0, i],
                radii[i],
                facecolor=col,
                edgecolor="#222222",
                lw=0.8,
                alpha=0.70,
                zorder=5,
            )
        )

    cx.legend(
        handles=[
            plt.Line2D([0], [0], color="#333333", lw=2.2, ls="-", label="True 1920 Hz"),
            plt.Line2D(
                [0],
                [0],
                color="#333333",
                lw=1.3,
                ls=":",
                label=f"Passive ({gal['passive_eval_mm']:.0f} mm)",
            ),
            plt.Line2D(
                [0],
                [0],
                color="#333333",
                lw=1.6,
                ls="--",
                label=f"Active ({gal['active_eval_mm']:.0f} mm)",
            ),
        ],
        loc="upper right",
        fontsize=7.1,
        frameon=True,
        framealpha=0.94,
        edgecolor="#d8d6cf",
    )
    # Compact parameter recovery annotation box
    tv = gal["true_vec"]
    pv = gal["passive_mean_vec"]
    av = gal["active_mean_vec"]
    info = (
        f"g: {pv[0]:.2f}→{av[0]:.2f} (true {tv[0]:.2f})\n"
        f"γ: {pv[1]:.2f}→{av[1]:.2f} (true {tv[1]:.2f})\n"
        f"Parent RMSE: {gal['passive_rmse_mm']:.0f}→{gal['active_rmse_mm']:.0f} mm"
    )
    cx.text(
        0.03,
        0.04,
        info,
        transform=cx.transAxes,
        fontsize=7.2,
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "#d0cec7",
            "alpha": 0.94,
        },
        zorder=6,
    )
    cx.set(
        xlim=(-0.95, 0.95),
        ylim=(-0.05, 1.15),
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
        title=f"(c) Held-out edit · {gal['eval_label']}",
    )

    for axis in (ax, bx, cx):
        axis.grid(True, alpha=0.35)
        axis.set_axisbelow(True)

    save(fig, root, "structural-ood-gallery")


def draw(root: Path):
    data = _load(root)
    _draw_generalization(data, root)
    _draw_active_tempering(data, root)
    names = ["structural-generalization", "structural-active-tempering"]
    if data.get("galleries"):
        _draw_ood_gallery(data, root)
        names.append("structural-ood-gallery")
    return {"figures": names}


def draw_solver(root):
    rows = _load(root)["cases"]
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for hz, color, line in [(1920, BLUE, "-"), (3840, RUST, "--")]:
        cases = [r for r in rows if r["hz"] == hz]
        errors = np.sort([r["rmse_mm"] for r in cases])
        ax.step(np.maximum(errors, 1e-9), np.arange(1, len(errors) + 1) / len(errors),
                where="post", color=color, ls=line, label=f"{hz} Hz")
        counts = sorted({r["n"] for r in cases})
        ratios = [np.median([r["reference_ms"] / r["adaptive_ms"] for r in cases if r["n"] == n]) for n in counts]
        bx.plot(counts, ratios, color=color, ls=line, marker="o", label=f"{hz} Hz")
    ax.axvline(1, ls=":", color=GREY)
    ax.set(xscale="log", xlabel=r"Path RMSE (mm; plotted floor $10^{-9}$)", ylabel="Fraction of edits",
           title="(a) Errors against same-rate reference")
    bx.axhline(1, ls=":", color=GREY)
    bx.set(xticks=counts, xlabel="Disks in scene", ylabel="Median paired speedup (×)", title="(b) Pymunk time / adaptive time")
    for axis in (ax, bx):
        axis.grid(axis="y")
        axis.legend()
    save(fig, root, "world-solver-audit")
    return {"figures": ["world-solver-audit"]}


def draw_repairs(root):
    data = _load(root)
    style()
    counts = sorted(map(int, data["by_n"]))
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    records = [data["by_n"][str(n)] for n in counts]
    for y, n, row in zip(range(len(counts)), counts, records, strict=True):
        radii = (
            np.array([r["median_spread_m"] for r in row["evaluation"]])
            * row["q_path"]
            * 1000
        )
        ax.plot(np.quantile(radii, [0.1, 0.9]), [y, y], color=BLUE)
        ax.plot(np.median(radii), y, "o", color=BLUE)
    ax.set(
        yticks=range(len(counts)),
        yticklabels=[f"{n} disks" for n in counts],
        xlabel="Tube radius (mm; median and 10–90%)",
        title="(a) Trajectory uncertainty",
    )
    coverage = [r["covered"] / len(r["evaluation"]) for r in records]
    bx.plot(counts, coverage, "o-", color=GREEN)
    bx.axhline(1 - data["config"]["alpha"], color=GREY, ls=":")
    bx.set(
        xticks=counts,
        xlabel="Disks in new layout",
        ylabel="Whole-parent coverage",
        ylim=(0, 1.05),
        title="(b) Both reference rates",
    )
    for rule, col, marker, label in [
        ("nominal", BLUE, "o", "Center only"),
        ("stencil", ORANGE, "^", "Tolerance corners"),
        ("calibrated", GREEN, "s", "Calibrated lower bound"),
    ]:
        x = [r["decisions"][rule]["proposed"] for r in records]
        y = [r["decisions"][rule]["robust"] for r in records]
        cx.scatter(
            sum(x), sum(y), marker=marker, color=col, s=50, label=label, zorder=3
        )
    lim = max(1, sum(r["decisions"]["nominal"]["proposed"] for r in records))
    cx.plot([0, lim], [0, lim], ls=":", color=GREY)
    cx.set(
        xlabel="Proposals on initially failing parents",
        ylabel="Tolerance-verified repairs",
        title="(c) Selection after one probe",
    )
    cx.legend(fontsize=8)
    for axis in (ax, bx, cx):
        axis.grid(alpha=0.35)
    save(fig, root, "structural-repairs")
    names = ["structural-repairs"]
    if _draw_bumper_repairs(data, root):
        names.append("structural-bumper-repairs")
    return {"figures": names}


def _draw_bumper_repairs(data, root):
    """First verified bumper repair and first false center among nominal selections."""
    from .structural_repairs import select

    goal = data["config"]["goal_m"]
    examples = {}
    records = sorted((r for cohort in data["by_n"].values() for r in cohort["evaluation"]),
                     key=lambda r: r["seed"])
    for row in records:
        if max(row["initial_travel_m"]) >= goal:
            continue
        chosen = select(row, goal, "nominal")
        if chosen is None or not chosen["label"].startswith(("bmp_", "second_bumper")):
            continue
        truth = np.array(chosen["truth_m"])
        if truth.min() >= goal:
            examples.setdefault("Verified repair", (row, chosen))
        elif truth[:, 0].min() < goal:
            examples.setdefault("Failed at center", (row, chosen))
    if len(examples) < 2:
        return False
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    step = 1000 * data["config"]["tolerance"]["position_m"]
    labels = ["Original", "Selected\ncenter", *[f"({a*step:+g}, {b*step:+g})" for a in (-1,1) for b in (-1,1)]]
    for ax, key in zip(axes, ("Verified repair", "Failed at center"), strict=True):
        row, chosen = examples[key]
        values = 1000*np.column_stack((row["initial_travel_m"], chosen["truth_m"]))
        ax.axhline(1000*goal, color=GREY, ls=":", label="Goal")
        ax.scatter(np.arange(1,6),1000*np.array(chosen["mean_m"]), marker="x", color=BLUE, label="Predicted mean")
        for j, (col, marker, label) in enumerate(((GREEN,"o","1920 Hz"),(RUST,"^","3840 Hz"))):
            ax.scatter(np.arange(6) + .08*(2*j-1), values[j], marker=marker,
                       color=col, s=27, label=label)
        ax.axvline(1.5, color="#cfcfcf", lw=.8)
        ax.set(xticks=np.arange(6), xticklabels=labels, title=f"{key} · scene {row['seed']}",
               xlabel="Execution error about selected shift (x, y in mm)")
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y")
    axes[0].set_ylabel("Mean peak receiver travel (mm)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=9)
    save(fig, root, "structural-bumper-repairs")
    return True


def draw_particles(root):
    data = _load(root)
    style()
    from .relay_probability import estimate

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.3, 3.8), layout="constrained")
    reference = {(r["parent"], r["drops"]): r["rmse_mm"] for r in data["parents"] if r["proposal"] == "original"}
    for name, budget, color, ls, marker, label in [
        ("original", 24, BLUE, "--", "^", "24 particles"),
        ("half_prior", 24, ORANGE, ":", "s", "24, half-prior first round"),
        ("half_prior", 96, GREEN, "-", "o", "96, half-prior first round"),
    ]:
        rows = [
            r for r in data["summary"] if (r["proposal"], r["budget"]) == (name, budget)
        ]
        for axis, key in ((ax, "median_ess"), (bx, "ess_at_least_four")):
            axis.plot(
                [r["drops"] for r in rows],
                [r[key] for r in rows],
                color=color,
                ls=ls,
                marker=marker,
                label=label,
            )
        if name != "original":
            for row in rows:
                m = row["drops"]
                group = [r for r in data["parents"] if (r["drops"], r["proposal"], r["budget"]) == (m, name, budget)]
                diff = estimate([r["rmse_mm"] - reference[r["parent"], m] for r in group])
                x = m + (-0.07 if budget == 24 else 0.07)
                cx.plot([x, x], diff["ci95"], color=color)
                cx.plot(x, diff["mean"], color=color, marker=marker)
    ax.axhline(4, color=GREY, ls=":")
    ax.set(ylabel="Median effective sample size", title="(a) Particle support")
    bx.set(ylabel=f"Parents with ESS ≥ 4 (of {rows[0]['parents']})", title="(b) Threshold attainment")
    cx.axhline(0, color=GREY, ls=":")
    cx.set(ylabel="Paired RMSE change (mm; 95% CI)", title="(c) Error vs original 24")
    ax.legend(fontsize=8)
    for axis in (ax, bx, cx):
        axis.set(xticks=[1, 2, 3], xlabel="Observed releases")
        axis.grid(axis="y")
    save(fig, root, "world-particle-audit")
    return {"figures": ["world-particle-audit"]}
