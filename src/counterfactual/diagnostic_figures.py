"""Numerical controls from the saved reference callbacks and frame residuals."""

import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save


def contact_replay(data, root):
    fig, ((ax, bx), (cx, dx)) = plt.subplots(
        2, 2, figsize=(11.2, 7.55), layout="constrained", width_ratios=[1.3, 1]
    )
    windows = data["launch"]
    labels = [f"{r['parent']}  ·  {r['drop']}" for r in windows]
    for i, r in enumerate(windows):
        contacts = r["contacts"]
        left = contacts[0]["first"] / 1920 if contacts else 0.21
        ax.hlines(i, left, r["window_last_tick"] / 1920, color="#ccd3d8", lw=1.8)
        if not contacts:
            ax.text(0.215, i - 0.07, "No contact", fontsize=10.4, va="bottom", color=GREY)
        for k, hit in enumerate(contacts):
            ax.plot(
                hit["first"] / 1920,
                i,
                "o" if k == 0 else "s",
                color=BLUE if k == 0 else ORANGE,
                ms=5.5,
                label=("Bumper" if k == 0 else "Next surface") if i == 1 else None,
            )
        if r["estimated_tick"] is not None:
            ax.plot(
                r["estimated_tick"] / 1920,
                i,
                "o",
                mfc="none",
                color=RUST,
                ms=10.4,
                mew=1.2,
                label="Single-impact fit" if i == 1 else None,
            )
        else:
            ax.plot(
                r["window_last_tick"] / 1920,
                i,
                "x",
                color=RUST,
                ms=7.5,
                label="No feasible fit" if i == 0 else None,
            )
        v = r["audit"]["max_mm"]
        bx.hlines(i, 0, v, color="#c5cdd3", lw=1.5)
        bx.plot(
            v,
            i,
            "s" if r["fallback"] else "o",
            ms=5.8,
            color=GREEN if r["fallback"] else RUST,
            label=("Prefix only" if r["fallback"] else "Window retained") if i < 2 else None,
        )
    for axis in (ax, bx):
        axis.set(yticks=range(len(windows)), yticklabels=labels, ylim=(len(windows) - 0.35, -0.78))
        axis.tick_params(axis="y", labelsize=10.6)
        axis.grid(axis="x")
    ax.set(xlabel="Time since release (s)", xlim=(0.19, 0.65), title="(a) Which impact did the fit capture?")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        fontsize=10.5,
        columnspacing=1.1,
        handlelength=1.2,
    )
    bx.set(xlabel="Peak position error (mm)", xlim=(-7, 320), title="(b) Window error at true parameters")
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        fontsize=10.5,
        columnspacing=1,
        handlelength=1.1,
    )
    cases = [r for r in data["repairs"] if r["parent"] == 560105 and r["case"] == "original"]
    for r in cases:
        hz = r["hz"]
        c, marker, ls = (BLUE, "o", "-") if hz == 1920 else (GREEN, "s", "--")
        onset = r["actual_bumper"][0]["tick"] / hz
        e = np.array(r["adaptive"]["max_by_frame_mm"])
        cx.axvline(onset, ls=":", lw=1.2, color=c)
        cx.plot(np.arange(len(e)) / 60, e, color=c, ls=ls, label=f"{hz} Hz")
        it = r["iterations"]
        x = [int(k) for k in it]
        dx.plot(
            x, [v["same_rate_rmse_mm"] for v in it.values()], marker=marker, ls=ls, color=c, label=f"{hz} Hz"
        )
    cx.text(
        0.247,
        0.955,
        "Dotted lines mark bumper contact",
        transform=cx.transAxes,
        ha="left",
        va="top",
        color=GREY,
        fontsize=10.3,
    )
    cx.set(
        xlim=(1, 2),
        ylim=(-1, 40),
        xlabel="Time since release (s)",
        ylabel="Largest disk error (mm)",
        title="(c) Shelf and bumper together in 560105",
    )
    dx.set(
        xscale="log",
        xticks=x,
        xticklabels=[str(i) for i in x],
        xlabel="Iterations in both solvers",
        ylabel="Path RMSE (mm)",
        title="(d) Sensitivity to solver iterations",
    )
    dx.minorticks_off()
    for axis in (cx, dx):
        axis.grid(axis="y")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=10.7, handlelength=1.6)
    save(fig, root, "contact-replay")
    return ["contact-replay"]
