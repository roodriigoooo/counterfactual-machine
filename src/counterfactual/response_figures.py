"""Statistical comparisons of intervention-response and contact representations."""

import numpy as np

from .factor_figures import INK, _intervals, _paired
from .figures import BLUE, GREEN, GREY, ORANGE, RUST, Circle, plt, save

ARM = (
    ("direct", "Direct", GREY),
    ("product", "Independent", RUST),
    ("paired", "Paired", BLUE),
    ("unchanged", "Unchanged only", ORANGE),
    ("projection", "Projection", GREEN),
)


def _below(axis, columns=2):
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=columns,
        handlelength=1.2,
        columnspacing=1.25,
        fontsize=10.7,
    )


def response(data, root):
    stats = data["summary"]
    results = stats["arms"]
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.05, 3.65), layout="constrained", width_ratios=[1, 1, 0.91]
    )
    names = [label for _, label, _ in ARM]
    contrasts = [(arm + "-direct", label, c) for arm, label, c in ARM[1:]]
    _intervals(ax, contrasts, stats["paired"], "crps_mm", reference=0)
    ax.set(title="(a) Relative to direct prediction", xlabel="Change in CRPS (mm)")
    ax.text(
        0.5,
        -0.255,
        "Negative favors adjustment",
        color=INK,
        fontsize=10.8,
        ha="center",
        transform=ax.transAxes,
    )
    _paired(
        bx,
        names,
        *[[results[a][group]["mean"] for a, _, _ in ARM] for group in ("unchanged_mm", "changed_mm")],
        ("Unchanged", "Changed"),
    )
    bx.set(title="(b) Which edits benefit?", xlabel="CRPS of worst excursion (mm)")
    _below(bx)
    _paired(
        cx,
        names,
        *[[results[a]["decisions"][field] for a, _, _ in ARM] for field in ("robust", "proposed")],
        ("Verified", "Proposed"),
        colors=(GREEN, INK),
    )
    cx.set(title="(c) After calibration", xlabel=f"Count per {stats['parents']} failures")
    _below(cx)
    save(fig, root, "paired-response")
    return ["paired-response"]


def opportunity(data, root):
    summary = data["summary"]
    arms = [
        ("turn", "Turn", GREY),
        ("nullable", "Allow miss", BLUE),
        ("censor", "Censor", ORANGE),
        ("first", "Earlier fit", GREEN),
    ]
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.75, 3.52), layout="constrained", width_ratios=[0.95, 1.08, 1.13]
    )
    records = [summary["arms"][k] for k, _, _ in arms]
    names = [s for _, s, _ in arms]
    for i, (record, (_, _, color)) in enumerate(zip(records, arms, strict=True)):
        x = record["exceptions"]
        ax.plot([0, x], [i, i], color=color, lw=1.4)
        ax.plot(x, i, "o", color=color, ms=6)
        ax.text(x + 0.8, i, str(x), va="center", color=INK)
    ax.set(
        yticks=range(4),
        yticklabels=names,
        ylim=(3.5, -0.5),
        xlim=(-0.7, 22.5),
        xticks=[0, 5, 10, 15, 20],
        title="(a) Physical fit of the window",
        xlabel=f"Exceptions in {len(data['rows']) * 2:,} windows",
    )
    ax.grid(axis="x")
    arms2 = [
        ("first-turn", "Earlier − turn", GREEN),
        ("first-censor", "Earlier − censor", ORANGE),
        ("nullable-turn", "Allow miss − turn", BLUE),
    ]
    for axis, group, title in [
        (bx, "all", f"(b) All {summary['parents']:,} scenes"),
        (cx, "earlier", f"(c) {summary['earlier_parents']} with earlier approach"),
    ]:
        records = {}
        for key, _, _ in arms2:
            row = summary["paired"][key][group]
            if row:
                records[key] = {"mean": row["mean"] * 1000, "ci95": np.asarray(row["ci95"]) * 1000}
        _intervals(axis, arms2, records, reference=0)
        axis.set(title=title, xlabel=r"Change in normalized CRPS ($\times 10^{-3}$)")
    save(fig, root, "contact-opportunity")
    return ["contact-opportunity"]


def _capsule(ax, s):
    from matplotlib.patches import Polygon

    a, b = np.array(s["a"]), np.array(s["b"])
    r = s["radius"]
    v = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-v[1], v[0]]) * r
    color = "#a2abb5"
    ax.add_patch(Polygon([a - normal, b - normal, b + normal, a + normal], facecolor=color, edgecolor="none"))
    for p in (a, b):
        ax.add_patch(Circle(p, r, facecolor=color, edgecolor="none"))


def route_example(data, root):
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.45, 4.05), layout="constrained", width_ratios=[1, 0.99, 1.03]
    )
    world = data["world"]
    for s in world["segments"]:
        _capsule(ax, s)
    for b in world["bumpers"]:
        ax.add_patch(Circle(b["position"], b["radius"], facecolor="#e1e5e8", edgecolor=GREY, lw=1.1))
    for j, (r, c, label, marker) in enumerate(
        zip(data["releases"], (BLUE, GREEN), ("Original", "Probe"), ("o", "s"), strict=True)
    ):
        xy = np.array(r["xy"])
        ax.plot(*xy.T, color=c, lw=1.8, label=label)
        nearest = r["closest_tick"]
        ax.add_patch(
            Circle(xy[nearest], world["bodies"][0]["radius"], facecolor=c + "15", edgecolor=c, lw=1.4)
        )
        ax.plot(*xy[nearest], marker, color=c, ms=4.5)
        ramp = next(s for s in world["segments"] if s["id"] == r["later"])
        ab = np.subtract(ramp["b"], ramp["a"])
        offset = xy - ramp["a"]
        along = np.clip((offset @ ab) / (ab @ ab), 0, 1)
        distance = np.linalg.norm(offset - along[:, None] * ab, axis=1)
        # A pale outline at actual ramp contact explains the separation
        # between the path of the center and the capsule surface.
        ticks = np.flatnonzero(distance <= world["bodies"][0]["radius"] + ramp["radius"])
        if ticks.size:
            ax.add_patch(
                Circle(
                    xy[ticks[0]],
                    world["bodies"][0]["radius"],
                    facecolor="none",
                    edgecolor=c,
                    lw=1,
                    alpha=0.56,
                )
            )
        gap = np.array(r["gap_m"]) * 1000
        t = np.arange(len(gap)) * 1000 / data["hz"]
        bx.plot(t, gap, color=c, lw=1.8, label="Bumper" if j == 0 else "Shelf")
        sensor = np.array(r["measured_gap_m"]) * 1000
        bx.plot(np.arange(len(sensor)) * 1000 / 60, sensor, marker, mec=c, mfc="white", mew=1.25, ms=5.6)
        bx.plot(t[nearest], gap[nearest], marker, color=c, ms=5.4)
    ax.set(
        aspect="equal",
        xlim=(-0.37, 0.179),
        ylim=(0.307, 0.856),
        xlabel="Horizontal position (m)",
        ylabel="Height (m)",
        title=f"(a) Two releases in {data['parent']}",
    )
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1])
    ax.text(-0.298, 0.435, "Bumper", color=INK, fontsize=10.3, ha="center")
    ax.text(0.055, 0.666, "Shelf", color=INK, fontsize=10.3, ha="center")
    ax.text(-0.143, 0.328, "Ramp", color=INK, fontsize=10.3, ha="center")
    _below(ax)
    bx.axhline(0, ls=":", color=GREY, lw=1.1)
    bx.set(
        xlim=(293, 371),
        ylim=(-6, 45),
        ylabel="Surface clearance (mm)",
        xlabel="Time since release (ms)",
        title="(b) A graze and a near miss",
    )
    bx.grid(axis="y")
    bx.plot([], [], "o", mec=GREY, mfc="white", mew=1.15, ms=5.4, label="60 Hz sensor")
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncol=3,
        fontsize=10.3,
        handlelength=1.15,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    for name, c, ls, lab in [
        ("early", GREY, "-.", "Stop early"),
        ("turn", RUST, "--", "Later turn"),
        ("continued", GREEN, "-", "Continue on miss"),
    ]:
        record = data["releases"][-1][name]
        cx.step(
            [0.45, *record["restitution"], 0.95],
            [0, *record["cdf"], 1],
            where="post",
            color=c,
            ls=ls,
            lw=1.85,
            label=lab,
        )
    cx.axvline(data["restitution"], ls=":", color=INK, lw=1.35, label="Truth")
    cx.set(
        xlim=(0.45, 0.95),
        ylim=(-0.022, 1.025),
        ylabel="Cumulative probability",
        xlabel="Striker restitution",
        title="(c) What both releases imply",
    )
    cx.grid(axis="y")
    _below(cx)
    save(fig, root, "route-example")
    return ["route-example"]


def continuation(data, root):
    summary = data["summary"]
    results = summary["exposed_scores"]
    cases = []
    for r in data["rows"]:
        if "contacts" not in r:
            continue
        for i, c in enumerate(r["contacts"]):
            if not c:
                continue
            # Use the observations available at this release, without
            # introducing the second drop to classify the first.
            prob = []
            for s in r["runs"][i]:
                if i in s["indices"]:
                    j = s["indices"].index(i)
                    prob.append(np.asarray(s["probabilities"]) @ np.asarray(s["routes"])[:, j])
            if prob:
                cases.append((np.mean(prob), c["hit"]))
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.9, 3.65), layout="constrained", width_ratios=[0.95, 1.09, 1.06]
    )
    for actual, color, y, label in [(False, BLUE, 0, "Miss"), (True, GREEN, 1, "Hit")]:
        p = sorted([p for p, truth in cases if truth == actual])
        # Area scales with frequency. Bins use a linear probability scale.
        k = np.clip(np.floor(np.array(p) * 20).astype(int), 0, 19)
        mids = []
        counts = []
        for j in np.unique(k):
            selected = np.array(p)[k == j]
            mids.append(selected.mean())
            counts.append(len(selected))
        ax.scatter(
            mids,
            np.full(len(mids), y),
            s=np.array(counts) * 1.65 + 16,
            c=color,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.6,
        )
        wrong = sum((v >= 0.5) != actual for v in p)
        ax.text(
            0.5,
            y + 0.28,
            f"{label}  ·  {len(p) - wrong} / {len(p)} correct",
            fontsize=11.2,
            color=INK,
            ha="center",
        )
    ax.vlines([0.5, 0.5], [-0.43, 0.4], [0.145, 1.15], color=GREY, ls=":", lw=1.1, zorder=0)
    ax.set(
        xlim=(-0.13, 1.13),
        ylim=(-0.43, 1.55),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[],
        title=f"(a) {len(cases)} close passes",
        xlabel="Inferred probability of an early hit",
    )
    ax.text(
        0.5,
        -0.245,
        "Circle area reflects frequency",
        transform=ax.transAxes,
        ha="center",
        color=INK,
        fontsize=10.6,
    )
    stats = summary["paired"]
    contrasts = [
        ("continued-" + key, label, color)
        for key, label, color in [
            ("first", "Stop early", GREY),
            ("turn", "Later turn", RUST),
            ("nullable", "Allow miss", BLUE),
            ("twice", "Double points", ORANGE),
            ("hard", "Single route", GREEN),
        ]
    ]
    scores = {
        k: {"mean": r["exposed"]["mean"] * 1000, "ci95": np.asarray(r["exposed"]["ci95"]) * 1000}
        for k, r in stats.items()
    }
    _intervals(bx, contrasts, scores, reference=0)
    bx.set(title="(b) Continue on miss vs controls", xlabel=r"Change in normalized CRPS ($\times 10^{-3}$)")
    bx.text(
        0.5,
        -0.245,
        f"{summary['exposed']} scenes with a close pass",
        transform=bx.transAxes,
        ha="center",
        color=INK,
        fontsize=10.6,
    )
    _paired(
        cx,
        ["Gravity", "Drag", "Restitution", "Friction"],
        results["nullable"]["by_parameter"],
        results["continued"]["by_parameter"],
        ("Allow miss", "Continue on miss"),
    )
    cx.set(xlabel="Normalized CRPS", title="(c) Which estimates improve?")
    _below(cx)
    save(fig, root, "contact-continuation-law")
    return ["contact-continuation-law"]


def sensor(data, root):
    """Receiver noise tails, the near-zero cost of filtering and forecast contrasts."""
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.35, 3.78), layout="constrained", width_ratios=[1.02, 0.96, 1.04]
    )
    levels = data["sensor"]["cutoff_mm"]
    eps = data["protocol"]["unchanged_m"] * 1000
    small = []
    for n, c, ls in [(4, BLUE, "-"), (5, ORANGE, "--"), (6, GREEN, "-.")]:
        rows = [r for r in data["rows"] if r["n"] == n]
        actual = np.concatenate([r["actual_peaks_m"] for r in rows]) * 1000
        obs = np.concatenate([r["raw_peaks_m"] for r in rows]) * 1000
        cutoff = levels[str(n)]
        fixed = np.sort(obs[actual <= eps])
        if len(fixed):
            ax.step(
                fixed, 1 - np.arange(len(fixed)) / len(fixed), color=c, ls=ls, where="pre", label=f"{n} disks"
            )
            ax.axvline(cutoff, ls=":", lw=1.22, color=c)
        for x, y in zip(obs, actual, strict=True):
            if eps < y <= 30:
                small.append((x, y, x > cutoff))
    ax.grid(axis="y")
    ax.set(
        xlabel="Measured peak (mm)",
        ylabel="Fraction at or above peak",
        title="(a) Stationary receivers",
        ylim=(-0.025, 1.025),
    )
    _below(ax, 3)
    bx.axvspan(min(levels.values()), max(levels.values()), facecolor="#e5e7eb", zorder=0)
    for keep, label, c, m in [(True, "Kept", BLUE, "o"), (False, "Set to zero", RUST, "s")]:
        pts = np.array([(x, y) for x, y, k in small if k == keep]).reshape(-1, 2)
        bx.plot(*pts.T, m, color=c, mfc="none", mew=1.2, ms=5.1, label=label)
    bx.set(
        xlabel="Measured peak (mm)",
        ylabel="True excursion (mm)",
        title="(b) Small real movements",
        xlim=(0, max(32, 1.03 * max((x for x, _, _ in small), default=30))),
        ylim=(-0.7, 31),
    )
    bx.plot([0, 31], [0, 31], ls=":", color=GREY, lw=1.2)
    bx.grid(axis="y")
    _below(bx)
    comparisons = [
        ("unfiltered-direct", "Raw − direct", RUST),
        ("projection-direct", "Filtered − direct", GREEN),
        ("projection-unfiltered", "Filtered − raw", BLUE),
    ]
    _intervals(cx, comparisons, data["changes"], reference=0)
    title = "Held-out forecasts" if data["stage"] == "evaluate" else "Development replay"
    cx.set(xlabel="Change in CRPS (mm)", title=f"(c) {title}")
    cx.text(
        0.5,
        -0.25,
        "Negative favors the first method",
        ha="center",
        color=INK,
        fontsize=10.7,
        transform=cx.transAxes,
    )
    name = "receiver-sensor" if data["stage"] == "evaluate" else "receiver-bias"
    save(fig, root, name)
    return [name]
