"""Numerical, probabilistic and transfer diagnostics from the frozen parent records."""

import numpy as np

from .factor_figures import INK, _intervals, _paired
from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save


def _compare(ax, rows, groups, *, scale=1, reference=0):
    for j, (name, values, color, marker) in enumerate(groups):
        y = np.arange(len(rows)) + (j - (len(groups) - 1) / 2) * 0.21
        stats = [values[k] for k, _ in rows]
        averages = np.array([s["mean"] for s in stats]) * scale
        lo, hi = np.array([s["ci95"] for s in stats]).T * scale
        ax.hlines(y, lo, hi, color=color, lw=1.35)
        ax.plot(averages, y, marker, ms=4.6, mec="white", mew=0.35, color=color, label=name)
    ax.axvline(reference, ls=":", color=GREY, lw=1.25)
    ax.set(yticks=range(len(rows)), yticklabels=[v for _, v in rows], ylim=(len(rows) - 0.5, -0.5))
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def integration(data, root):
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.6, 3.35), layout="constrained", width_ratios=[1.0, 1.05, 1.2]
    )
    for arm, color in (("grid", BLUE), ("sobol", GREEN)):
        for drops, ls in ((1, "--"), (2, "-")):
            times = np.sort(
                [np.mean([t["ms"] for t in r["runs"][arm]]) for r in data["rows"] if r["drops"] == drops]
            )
            label = ("Grid" if arm == "grid" else "Sobol") + (" · one" if drops == 1 else " · two")
            ax.step(
                times,
                np.arange(1, len(times) + 1) / len(times),
                where="post",
                color=color,
                ls=ls,
                label=label,
            )
    ax.set(
        xlabel="Integration time (ms)",
        ylabel="Fraction of parents",
        title="(a) One and two drops",
        xscale="log",
    )
    ax.minorticks_off()
    ticks = [2, 4, 8, 16, 32]
    ax.set_xticks(ticks, labels=ticks)
    ax.grid(axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        columnspacing=1.1,
        fontsize=10.2,
        handlelength=1.5,
    )
    methods = data["summary"]["2"]["methods"]
    names = ["Gravity", "Drag", "Restitution", "Friction"]
    _paired(
        bx, names, *[np.array(methods[key]["covered"]) * 100 for key in ("grid", "sobol")], ("Grid", "Sobol")
    )
    bx.axvline(90, ls=":", color=GREY, lw=1.25)
    bx.set(xlabel="Interval coverage (%)", title="(b) Two drops, 90% target")
    comparisons = [("sobol-grid", "Grid"), ("sobol-random", "Random"), ("sobol-uniform_drag", "Uniform drag")]
    _compare(
        cx,
        comparisons,
        [
            ("One drop", data["summary"]["1"]["paired"], BLUE, "o"),
            ("Two drops", data["summary"]["2"]["paired"], RUST, "s"),
        ],
        scale=1000,
    )
    cx.set(xlabel="Change in relative CRPS (× $10^{-3}$)", title="(c) Sobol minus control")
    cx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        handlelength=0.8,
        columnspacing=1.1,
        fontsize=10.5,
    )
    save(fig, root, "launch-integration")
    return ["launch-integration"]


def weights(data, root):
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.9, 3.65), layout="constrained", width_ratios=[0.95, 1, 1.15]
    )
    summary = data["summary"]
    labels = ["Uniform", "Path", "Striker", "Receivers", "First 1.0 s", "Increments", "Excursion"]
    groups = list(dict.fromkeys(k.split("/")[0] for k in data["dictionary"]))
    coefficients = np.array([v["stack"]["coefficients"] for v in data["models"].values()])
    mass = (
        np.stack([coefficients[:, [k.split("/")[0] == g for k in data["dictionary"]]].sum(1) for g in groups])
        * 100
    )
    y = np.arange(len(groups))
    ax.hlines(y, mass.min(1), mass.max(1), color=GREY, lw=1.05)
    for i, x in enumerate(mass.T):
        ax.plot(x, y, "o", mfc="white", mec=GREY, ms=4.3, mew=0.85, label="Seed" if i == 0 else None)
    ax.plot(mass.mean(1), y, "D", color=BLUE, ms=4.5, label="Mean")
    ax.set(
        yticks=y,
        yticklabels=labels,
        ylim=(len(y) - 0.45, -0.55),
        xlabel="Fitted weight (%)",
        title="(a) Where the weight goes",
    )
    ax.grid(axis="x")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        handlelength=1,
        columnspacing=1,
        fontsize=10.5,
    )
    for arm, ls, marker, color, label in (
        ("fixed", "--", "s", BLUE, "Fixed scale"),
        ("stack", "-", "o", GREEN, "Fitted weights"),
    ):
        y = [summary["arms"][f"launch{k}_{arm}"]["energy_mm"]["mean"] for k in (4, 8, 24)]
        bx.plot([4, 8, 24], y, ls=ls, marker=marker, ms=5, color=color, label=label)
    bx.set(
        xticks=[4, 8, 24],
        xlabel="Worlds before compression",
        ylabel="Joint energy score (mm)",
        title="(b) The simulation budget",
    )
    bx.grid(axis="y")
    bx.legend(loc="upper right", fontsize=10.5, handlelength=1.7)
    _intervals(
        cx,
        [
            ("launch8_stack-launch8_uniform", "Fit − uniform worlds", BLUE),
            ("launch8_stack-launch8_scalar", "Fit − fixed scale", BLUE),
            ("launch8_stack-launch8_temperatures", "Fit − scale mix", BLUE),
            ("launch8_stack-launch8_equal", "Fit − equal rules", BLUE),
            ("edge8_stack-launch8_stack", "Edge − launch", GREEN),
            ("edge8_stack-momentum8_stack", "Edge − momentum", GREEN),
        ],
        summary["paired"],
        "energy_mm",
        reference=0,
    )
    cx.set(xlabel="Paired change in energy (mm)", title="(c) Eight worlds")
    cx.text(
        0.5,
        -0.28,
        "Lower favors the first method",
        ha="center",
        transform=cx.transAxes,
        fontsize=11,
        color=INK,
    )
    save(fig, root, "predictive-weights")
    return ["predictive-weights"]


def confirmation(data, root):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained", width_ratios=[0.95, 1.15])
    calibration = data["calibration"]
    scales = data["protocol"]["noise_multipliers"]
    for trust, ls, c in ((1.0, "--", GREY), (0.99, "-", BLUE), (0.75, ":", RUST)):
        scores = sorted((r["scale"], r["nll"]) for r in calibration["fit"]["loss"] if r["trust"] == trust)
        ax.plot(*zip(*scores), ls=ls, color=c, marker="o", ms=3.7, label=f"{100 * trust:g}% momentum")
    fit = calibration["selected"]
    ax.plot(
        fit["scale"],
        fit["nll"],
        marker="*",
        color=ORANGE,
        mec=INK,
        mew=0.4,
        ms=11,
        zorder=5,
        label="Selected on fit",
    )
    ax.set(
        title="(a) Fitting the momentum control",
        xlabel="Noise multiplier",
        ylabel="Training log loss (nats)",
        xscale="log",
        xticks=scales,
        xticklabels=[f"{v:g}" for v in scales],
    )
    ax.minorticks_off()
    ax.legend(loc="best", fontsize=10.5)
    ax.grid(axis="y")
    rows = [
        ("edge_stack-momentum_stack", "Edge − momentum"),
        ("edge_stack-calibrated_stack", "Edge − tuned momentum"),
        ("adversarial_stack-edge_stack", "Adversarial − edge"),
    ]
    groups = []
    for label, key, color, marker in (
        ("One drop", "one_drop", BLUE, "o"),
        ("Two drops", "two_drops", RUST, "s"),
        ("Pooled", "both", INK, "D"),
    ):
        groups.append(
            (label, {k: v["energy_mm"] for k, v in data["summary"][key]["paired"].items()}, color, marker)
        )
    _compare(bx, rows, groups)
    bx.set(title="(b) Frozen decoder on new scenes", xlabel="Paired change in joint energy score (mm)")
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.42, -0.21),
        ncol=3,
        handlelength=0.9,
        columnspacing=1,
        fontsize=10.5,
    )
    save(fig, root, "edge-confirmation")
    return ["edge-confirmation"]
