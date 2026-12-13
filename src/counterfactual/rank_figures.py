"""Paper figures for forecast calibration, learned order statistics and exact search."""

import numpy as np

from .factor_figures import INK
from .figures import BLUE, GREEN, GREY, ORANGE, RUST, plt, save

POLICY = {
    "direct": "Direct",
    "projection": "Filtered",
    "conditional": "Conditional",
    "nullable": "Later turn",
    "continued": "Continue on miss",
}


def _legend(axis, columns=2, y=-0.21):
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=columns,
        columnspacing=1.1,
        fontsize=10.6,
        handlelength=1.3,
        handletextpad=0.45,
    )


def sensitivity(data, root):
    from .calibration_sensitivity import acceptance_table

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.1, 3.72), layout="constrained")
    strata = data["strata"]
    levels = {(s["calibration"], s["rank"]) for s in strata}
    ((n, rank),) = levels
    p = acceptance_table(n, rank)
    left = max(0, rank - int(0.14 * n))
    counts = np.arange(left, n + 1)
    ax.step(counts, (counts >= rank).astype(float), where="post", color=GREY, ls="--", label="Fixed cutoff")
    ax.plot(counts, p[left:], "o-", color=BLUE, label="Resampled cutoff", markersize=4)
    ax.grid(axis="y")
    ax.set(
        xlabel=f"Calibration scores at or below the command score (of {n})",
        ylabel="Probability of proposing",
        ylim=(-0.045, 1.055),
        title="(a) How stable is a proposal?",
    )
    ax.set_xticks(np.unique(np.r_[left, round((left + rank) / 2), rank, round((rank + n) / 2), n]))
    ax.annotate(
        f"Rank {rank}",
        xy=(rank, p[rank]),
        xytext=(rank - 0.058 * n, 0.72),
        fontsize=10.8,
        color=INK,
        ha="center",
        arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.75},
    )
    _legend(ax)
    bx.axvline(0, lw=1.1, ls=":", color=GREY, zorder=0)
    centers = np.asarray(data["difference_pp"])
    for key, delta, label, color, marker in (
        ("fixed_ci95_pp", 0.12, "Test only", BLUE, "o"),
        ("joint_ci95_pp", -0.12, "Test and calibration", RUST, "s"),
    ):
        endpoints = np.asarray(data[key])
        y = np.array([1.0, 0.0]) + delta
        bx.hlines(y, *endpoints.T, color=color, lw=1.55)
        bx.plot(centers, y, ls="none", marker=marker, color=color, ms=5.5, label=label)
    method, base = (POLICY[k] for k in data["arms"])
    bx.set(
        yticks=[0, 1],
        yticklabels=["Verified", "Proposed"],
        ylim=(-0.48, 1.48),
        title=f"(b) {method} minus {base.lower()}",
        xlabel="Change per 100 initial failures",
    )
    bx.grid(axis="x")
    _legend(bx)
    save(fig, root, "calibration-sensitivity")
    return ["calibration-sensitivity"]


def _stairs(ax, x, p, left, right, label, color, ls):
    x, p = np.asarray(x), np.asarray(p)
    order = np.argsort(x)
    ax.step(
        np.r_[left, x[order], right],
        np.r_[0, p[order].cumsum(), 1],
        where="post",
        label=label,
        color=color,
        ls=ls,
    )


def ranked_demo(data, root):
    from .decision_figures import _action_name, _playfield
    from .factor_figures import _paired

    d = data.get("decision")
    accepted = bool(data["verifications"])
    width = [1.1, 1, 1] if d else [1.1, 1]
    fig, axes = plt.subplots(
        1, len(width), figsize=(4.5 * len(width), 4.05), width_ratios=width, layout="constrained"
    )
    ax, cx = axes[0], axes[-1]
    if accepted:
        for j, path in enumerate(np.asarray(data["original_xy"][0]).transpose(1, 0, 2)):
            ax.plot(*path.T, color="#a8aeb5", lw=1.1, ls="--", zorder=1, label="Original" if j == 0 else None)
    _playfield(ax, data)
    if accepted:
        _legend(ax, 3, y=-0.30)
    action = _action_name(data["offsets"][0]) if accepted else "Original"
    ax.set_title(f"(a) {action} · {data['parent']}")
    goal = data["policy"]["goal_m"] * 1000
    rates = data["policy"]["reference_hz"]
    if accepted:
        bx = axes[1]
        raw, adjusted = np.asarray(d["direct_m"]) * 1000, np.asarray(d["projection_m"]) * 1000
        worst = data["worst_m"] * 1000
        full = np.r_[raw, adjusted, worst, goal]
        pad = max(5, 0.045 * np.ptp(full))
        left, right = full.min() - pad, full.max() + pad
        _stairs(bx, raw, d["weights"], left, right, "Direct", GREY, "--")
        _stairs(bx, np.array(d["support_m"]) * 1000, d["mass"], left, right, "Ranked", BLUE, "-")
        bx.axvline(worst, ls=":", lw=1.45, color=GREEN if worst >= goal else RUST, label="Measured")
        bx.set(
            xlim=(left, right),
            ylim=(-0.04, 1.04),
            xlabel="Worst excursion (mm)",
            ylabel="Cumulative probability",
            title="(b) Forecast and measured minimum",
        )
        bx.grid(axis="y")
        _legend(bx, 3, y=-0.235)
        e = data["offsets"][0]
        xx = np.arange(len(data["offsets"]))
        if e["kind"] == "segment_pose":
            ticks = ["Center", *map(str, xx[1:])]
            units = "Command center and numbered corners"
        else:
            a, b, unit = ("dx", "dy", "mm") if e["kind"] == "bumper_xy" else ("dvx", "dvy", "mm/s")
            ticks = [
                "Center",
                *(f"{(v[a] - e[a]) * 1000:+.0f}, {(v[b] - e[b]) * 1000:+.0f}" for v in data["offsets"][1:]),
            ]
            units = f"Horizontal, vertical offset ({unit})"
        for i, (color, marker) in enumerate(((BLUE, "o"), (GREEN, "s"))):
            cx.plot(
                xx + (i - 0.5) * 0.22,
                np.array(data["travel_m"][i]) * 1000,
                marker,
                color=color,
                ms=5,
                label=f"{rates[i]} Hz",
            )
        cx.axhline(d["lower_m"] * 1000, color=RUST, ls="--", lw=1.25, label="Lower bound")
        status = "Verified" if data["status"] == "verified" else "Failed"
        cx.set(
            title=f"(c) {status} · minimum {worst:.1f} mm",
            xticks=xx,
            xticklabels=ticks,
            xlabel=units,
            xlim=(-0.5, len(xx) - 0.5),
        )
        cx.tick_params(axis="x", labelsize=9.6)
    else:
        if d:
            bx = axes[1]
            spans = [(c["span"][0], c["span"][1]) for c in d["commands"]]
            names = [_action_name(c["edit"]) for c in d["commands"]]
            per_world = "queried_pairs" in d
            count = data["policy"]["inference"]["keep"] if per_world else 1
            queried = [j for j, _ in d["queried_pairs"]] if per_world else d["queried"]
            taken = [sum(a <= k < b for k in queried) for a, b in spans]
            available = [(b - a) * count for a, b in spans]
            unit = "paths" if per_world else "offsets"
            _paired(bx, names, taken, available, ("Evaluated", "Available"), colors=(BLUE, GREY))
            # An outlined square keeps the center marker visible for fully explored commands.
            bx.lines[-1].set(markerfacecolor="none", markersize=7.9, markeredgecolor=GREY, markeredgewidth=1)
            bx.set(
                xlim=(-2, 76) if per_world else (0, 9.5),
                xticks=(0, 20, 40, 60, 72) if per_world else (1, 3, 5, 7, 9),
                xlabel="Simulated paths" if per_world else "Execution offsets",
                title=f"(b) {sum(taken)} of {sum(available)} {unit} evaluated",
            )
            bx.tick_params(axis="y", labelsize=10)
            _legend(bx, y=-0.235)
        for track, hz, color, line in zip(
            data["original_xy"], rates, (BLUE, GREEN), ("-", "--"), strict=True
        ):
            xy = np.asarray(track)[:, 1:]
            curve = np.maximum.accumulate(np.linalg.norm(xy - xy[:1], axis=-1), axis=0).mean(1)
            cx.plot(np.arange(len(xy)) / 60, curve * 1000, color=color, ls=line, label=f"{hz} Hz")
        label = "(c) No command cleared the cutoff" if d else "(b) Outside the repair cohort"
        cx.set(
            title=label,
            xlabel="Time from release (s)",
            ylim=(0, 1.08 * max(goal, 1000 * max(data["original_m"]))),
        )
    cx.axhline(goal, ls=":", color=INK, lw=1.3, label="Goal")
    cx.set(ylabel="Receiver excursion (mm)")
    cx.grid(axis="y")
    _legend(cx, 2 if accepted else 3, y=-0.235)
    save(fig, root, "ranked-repair")
    return ["ranked-repair"]


def _average_ranks(data, key):
    # Each parent gets equal weight even when geometry excludes an action.
    coefficient = np.asarray(data["models"][key]["coefficient"])
    context = np.array(
        [
            np.mean([np.mean(run["context"], axis=0) for run in r["runs"].values()], axis=0)
            for r in data["rows"]
        ]
    )
    return (np.r_[1, context.mean(0)] @ coefficient).reshape(2, 4).sum(0)


def response_ranks(data, root):
    from .factor_figures import _intervals, _paired

    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.5, 3.76), layout="constrained", width_ratios=[1, 0.9, 1.06]
    )
    x = np.linspace(0, 1, 201)
    y = 1 - x
    transformed = [1 - y**4, 1 - y**4 - 4 * x * y**3, x**4 + 4 * x**3 * y, x**4]
    ax.plot(x, x, ls=":", lw=1.1, color=GREY)
    for f, c, ls, name in zip(
        transformed,
        (BLUE, GREEN, ORANGE, RUST),
        ("-", "--", "-.", "-"),
        ("1st", "2nd", "3rd", "4th"),
        strict=True,
    ):
        ax.plot(x, f, color=c, ls=ls, label=name)
    ax.set(
        title="(a) Four draws from one forecast",
        xlabel="Input cumulative probability",
        ylabel="Rank cumulative probability",
        xlim=(0, 1),
        ylim=(0, 1.01),
    )
    ax.grid(axis="y")
    _legend(ax, 4, y=-0.24)
    bx.axhline(25, color=GREY, lw=1.1, ls=":")
    for key, label, c, marker, line in (
        ("one_rate", "1,920 Hz", BLUE, "o", "--"),
        ("conditional", "Both rates", GREEN, "s", "-"),
    ):
        ranks = 100 * _average_ranks(data, key)
        bx.plot(np.arange(1, 5), ranks, marker=marker, color=c, ls=line, ms=5.2, label=label)
    bx.set(
        xticks=[1, 2, 3, 4],
        xlabel="Rank from smallest to largest",
        ylabel="Mean learned weight (%)",
        ylim=(0, None),
        title="(b) Which outcomes get weight?",
    )
    bx.grid(axis="y")
    _legend(bx, y=-0.24)
    comparisons = [
        ("conditional-direct", "Direct", GREY),
        ("conditional-projection", "Filtered", BLUE),
        ("conditional-pool", "Equal pool", ORANGE),
        ("conditional-pooled_min", "Min of pool", RUST),
        ("conditional-one_rate", "One rate", BLUE),
        ("conditional-constant", "Constant fit", GREEN),
    ]
    stats = data["summary"]
    _intervals(cx, comparisons, stats["paired"], "crps_mm", reference=0)
    cx.set(title="(c) Conditional fit minus controls", xlabel="Change in CRPS (mm)")
    cx.text(
        0.5,
        -0.262,
        "Negative favors the conditional fit",
        ha="center",
        color=INK,
        fontsize=10.5,
        transform=cx.transAxes,
    )
    save(fig, root, "response-ranks")

    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.5, 3.8), width_ratios=[1.08, 1, 1], layout="constrained"
    )
    arms = stats["arms"]
    methods = [
        ("direct", "Direct"),
        ("projection", "Filtered"),
        ("pooled_min", "Min of pool"),
        ("one_rate", "One rate"),
        ("constant", "Constant fit"),
        ("conditional", "Conditional fit"),
    ]
    names = [lab for _, lab in methods]
    _paired(
        ax,
        names,
        *[[arms[k][s]["mean"] for k, _ in methods] for s in ("unchanged_mm", "changed_mm")],
        ("Unchanged", "Changed"),
    )
    _legend(ax, y=-0.24)
    ax.set(title="(a) Did the edit change the paths?", xlabel="CRPS of worst excursion (mm)")
    _paired(
        bx,
        names,
        *[[arms[k]["decisions"][s] for k, _ in methods] for s in ("robust", "proposed")],
        ("Verified", "Proposed"),
        colors=(GREEN, INK),
    )
    bx.set(title="(b) After separate calibration", xlabel=f"Count per {stats['parents']} initial failures")
    _legend(bx, y=-0.24)
    for i, (k, _) in enumerate(methods):
        r = arms[k]
        missed = 100 * (1 - r["coverage"])
        cx.plot(missed, i + 0.11, "o", color=BLUE, ms=5.3, label="Bound miss" if not i else None)
        risk = r["decisions"]["risk"]
        if risk is not None:
            lo, hi = np.array(r["decisions"]["risk_ci95"]) * 100
            cx.plot([lo, hi], [i - 0.11] * 2, color=RUST, lw=1.55)
            cx.plot(risk * 100, i - 0.11, "s", color=RUST, ms=5, label="Failed proposal" if not i else None)
    cx.axvline(100 * data["protocol"]["alpha"], color=GREY, ls=":", lw=1.2)
    cx.set(
        yticks=np.arange(len(names)),
        yticklabels=names,
        title="(c) Among all or only accepted?",
        ylim=(len(names) - 0.45, -0.55),
        xlabel="Frequency (%)",
        xlim=(0, None),
    )
    cx.grid(axis="x")
    _legend(cx, y=-0.24)
    save(fig, root, "rank-decisions")
    return ["response-ranks", "rank-decisions"]


def search_audit(data, root):
    trace = data["example"]
    if trace:
        fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.3, 3.8), layout="constrained")
        steps, used = trace["steps"], trace["used"]
        early = steps[0]
        limits = np.concatenate([np.array(r["law"][0]) * 1000 for r in steps])
        pad = max(4, np.ptp(limits) * 0.05)
        for (x, p), label, color, ls in [
            (steps[-1]["law"], "Full", BLUE, "-"),
            (early["law"], "Center", GREEN, "--"),
            (early["envelope"], "Bound", RUST, "-."),
        ]:
            _stairs(ax, 1000 * np.array(x), p, limits.min() - pad, limits.max() + pad, label, color, ls)
        ax.grid(axis="y")
        ax.set(
            title=f"(a) Scene {trace['parent']} at the center",
            xlabel="Worst excursion (mm)",
            ylabel="Cumulative probability",
            ylim=(-0.04, 1.04),
        )
        _legend(ax, 3, -0.24)
        x = np.arange(1, len(steps) + 1)
        bx.axvspan(used + 0.5, len(steps) + 0.5, fc="#eef0f3", zorder=0)
        bx.axhline(trace["cutoff"], color=INK, lw=1.1, ls=":", label="Cutoff")
        bx.plot(x, [s["positive_upper"] for s in steps], "s-.", color=RUST, label="Bound", ms=4.4)
        bx.plot(x, [s["score"] for s in steps], "o-", color=BLUE, label="Score", ms=4.4)
        bx.set(
            xlim=(0.8, len(steps) + 0.25),
            xticks=x,
            xlabel="Execution checks",
            ylabel="Standardized margin",
            title=f"(b) Stop at check {used} of {len(steps)}",
        )
        bx.grid(axis="y")
        _legend(bx, 3, -0.24)
    else:
        fig, cx = plt.subplots(figsize=(5.1, 3.8), layout="constrained")
    grid = np.arange(max(r["total"] for r in data["rows"]) + 1)
    for key, label, c, ls in (
        ("full", "All offsets", GREY, ":"),
        ("mean", "Mean", BLUE, "--"),
        ("dual", "Dual", GREEN, "-"),
    ):
        x = sorted(
            [r["total"] if key == "full" else len(s[key]["offsets"]) for r in data["rows"] for s in r["runs"]]
        )
        x = np.array(x)
        cx.step(
            grid,
            np.searchsorted(x, grid, side="right") / len(x),
            where="post",
            lw=1.8,
            label=label,
            color=c,
            ls=ls,
        )
    cx.set(
        xlabel="Number of offsets simulated",
        ylabel="Fraction of decisions",
        title=f"{'(c) ' if trace else ''}{len(x):,} matched decisions",
        ylim=(-0.03, 1.035),
    )
    cx.grid(axis="y")
    _legend(cx, 3, -0.24)
    save(fig, root, "rank-search-audit")
    return ["rank-search-audit"]


def support(data, root):
    """Show what moving probability alone can achieve on the frozen support."""
    from .factor_figures import _intervals

    stats = data["summary"]
    ex = data["example"]
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.5, 3.8), width_ratios=[1.13, 1, 1.03], layout="constrained"
    )
    if ex:
        lo, hi, y = ex["left_mm"], ex["right_mm"], ex["target_mm"]
        p = (hi - y) / (hi - lo)
        pad = (hi - lo) * 0.1
        ax.fill_between([lo, y], 0, p, color=BLUE, alpha=0.15, lw=0)
        ax.fill_between([y, hi], p, 1, color=RUST, alpha=0.14, lw=0)
        ax.step([lo - pad, lo, hi, hi + pad], [0, p, 1, 1], where="post", label="Best mixture", color=BLUE)
        ax.step([lo - pad, y, hi + pad], [0, 1, 1], where="post", label="Measured", color=RUST, ls="--")
        ax.plot([lo, hi], [p, 1], "o", color=BLUE, ms=4.9)
        ax.set(
            ylim=(-0.04, 1.06),
            xlim=(lo - pad, hi + pad),
            ylabel="Cumulative probability",
            title=f"(a) Gap in scene {ex['parent']}",
            xlabel="Worst excursion (mm)",
        )
        if min(y - lo, hi - y) > 0.21 * (hi - lo):
            ax.set_xticks([lo, y, hi], [f"{v:.1f}" for v in (lo, y, hi)])
        ax.grid(axis="y")
        _legend(ax, y=-0.23)
    else:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No interior gaps", ha="center", va="center", transform=ax.transAxes)
    parts = [
        ("outside", "Outside range", BLUE),
        ("interior", "Between atoms", BLUE),
        ("rank_restriction", "Rank constraint", ORANGE),
        ("weight_choice", "Fitted weights", GREEN),
    ]
    _intervals(bx, parts, stats["crps_mm"], "all")
    bx.set(xlim=(0, None), title="(b) Contributions to score", xlabel="Mean CRPS (mm)")
    total = stats["crps_mm"]["fitted"]["all"]["mean"]
    bx.text(0.5, -0.26, f"Total {total:.2f} mm", ha="center", transform=bx.transAxes, color=INK, fontsize=11)
    labels = [
        ("solvable", "On menu"),
        ("support", "In range"),
        ("unrestricted", "Any weights"),
        ("rank", "Any rank mix"),
        ("forecast", "Fitted rule"),
        ("selected", "Verified"),
    ]
    y = np.arange(len(labels))
    counts = [stats["counts"][k]["parents"]["mean"] for k, _ in labels]
    cx.hlines(y, 0, counts, color="#b4c1c9", lw=1.45)
    for j, v in enumerate(counts):
        c = GREEN if j == len(labels) - 1 else BLUE if j < 4 else INK
        cx.plot(v, j, "o", color=c, ms=5.1)
        cx.annotate(
            f"{v:.1f}", (v, j), (6, 0), textcoords="offset points", va="center", color=c, fontsize=10.8
        )
    cx.set(
        yticks=y,
        yticklabels=[label for _, label in labels],
        ylim=(len(labels) - 0.5, -0.5),
        title="(c) Can a valid repair qualify?",
        xlim=(0, max(1, max(counts)) * 1.26),
        xlabel="Solvable scenes remaining",
    )
    cx.text(
        0.5, -0.26, "Original cutoff held fixed", ha="center", transform=cx.transAxes, fontsize=11, color=INK
    )
    cx.grid(axis="x")
    save(fig, root, "response-support")
    return ["response-support"]


def route_decisions(data, root):
    from .factor_figures import _intervals, _paired

    stats, screen = data["summary"], data["screen"]
    primary = stats["paired"]["continued-nullable"]
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(13.5, 3.8), layout="constrained", width_ratios=[0.89, 1.03, 1.15]
    )
    sizes = data["protocol"]["sizes"]
    for part, name, color, marker, style in [
        (data["calibration"]["screen"], "Calibration", GREY, "s", "--"),
        (screen, "Evaluation", BLUE, "o", "-"),
    ]:
        percent = [100 * part[str(n)]["flagged"] / part[str(n)]["eligible"] for n in sizes]
        ax.plot(sizes, percent, marker=marker, ls=style, color=color, label=name, ms=5.3)
    ax.set(
        xticks=sizes,
        ylim=(0, None),
        xlabel="Disks in scene",
        ylabel="Earlier opportunity (%)",
        title="(a) Among initial failures",
    )
    ax.grid(axis="y")
    _legend(ax, y=-0.23)
    values = {"all": primary["crps_mm"], **primary["by_route_mm"]}
    groups = [
        ("all", "All flagged", INK),
        ("likely_hit", "Likely hit", BLUE),
        ("likely_miss", "Likely miss", GREEN),
        ("ambiguous", "Uncertain", ORANGE),
    ]
    _intervals(bx, groups, {k: v for k, v in values.items() if v is not None}, reference=0)
    bx.set(xlabel="Change in CRPS (mm)", title="(b) Continue minus later turn")
    bx.text(
        0.5,
        -0.26,
        "Negative favors continuation",
        ha="center",
        transform=bx.transAxes,
        fontsize=10.7,
        color=INK,
    )
    methods = (
        ("grid", "Grid"),
        ("nullable", "Later turn"),
        ("hard", "Hard route"),
        ("continued", "Continue"),
    )
    _paired(
        cx,
        [label for _, label in methods],
        *[[stats["arms"][k]["decisions"][field] for k, _ in methods] for field in ("robust", "proposed")],
        ("Verified", "Proposed"),
        colors=(GREEN, INK),
    )
    cx.set(
        title="(c) After separate calibration",
        xlabel=f"Count per {stats['parents']} flagged scenes",
        xlim=(0, None),
    )
    _legend(cx, y=-0.23)
    save(fig, root, "route-decisions")
    return ["route-decisions"]


def timing(data, root):
    rows = data["rows"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 3.95), layout="constrained")
    for n, c, marker in [(4, BLUE, "o"), (5, GREEN, "s"), (6, RUST, "^")]:
        sub = [r for r in rows if r["n"] == n]
        if not sub:
            continue
        calls = np.array([[r["calls"][k] for k in ("full", "lazy")] for r in sub])
        t = np.array([[r["search_s"][k] for k in ("full", "lazy")] for r in sub])
        ax.scatter(
            calls[:, 0] / calls[:, 1],
            t[:, 0] / t[:, 1],
            s=39,
            c=c,
            marker=marker,
            ec="white",
            lw=0.65,
            label=f"{n} disks",
            zorder=3,
        )
        for j, r in enumerate(sorted(sub, key=lambda v: v["total_s"]["full"])):
            y = (n - 4) * (len(sub) + 1) + j
            right, left = r["total_s"]["full"], r["total_s"]["lazy"]
            bx.plot([left, right], [y, y], color=c, lw=1.35)
            bx.plot(left, y, "o", ms=5, color=c, label="World" if y == 0 else None)
            bx.plot(
                r["total_s"]["offset"], y, "|", ms=8, mew=1.4, color=c, label="Offset" if y == 0 else None
            )
            bx.plot(right, y, "o", mfc="white", mec=c, ms=5, label="Full menu" if y == 0 else None)
    high = max(ax.get_xlim()[1], ax.get_ylim()[1], 1.15)
    ax.plot([1, high], [1, high], ls=":", color=GREY, lw=1.15)
    ax.grid(axis="both")
    ax.set(
        xlim=(0.8, high),
        ylim=(0.8, high),
        xlabel="Reduction in simulated paths (×)",
        ylabel="Search speedup (×)",
        title="(a) Search after fitting the worlds",
    )
    size = len(rows) // 3
    bx.set(
        xlim=(0, None),
        yticks=[i * (size + 1) + (size - 1) / 2 for i in range(3)],
        yticklabels=["4 disks", "5 disks", "6 disks"],
        ylabel="One row per scene",
        title="(b) Including probe choice and fitting",
        xlabel="Total planning time (s)",
    )
    bx.invert_yaxis()
    bx.grid(axis="x")
    _legend(ax, 3, -0.215)
    _legend(bx, 3, -0.215)
    save(fig, root, "rank-timing")
    return ["rank-timing"]


def sparse(data, root):
    """How can we stop before all simulated worlds have been observed?"""
    ex = data["example"]
    if ex:
        fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.5, 3.95), layout="constrained")
        steps, used = ex["steps"], ex["used"]
        x = np.arange(1, len(steps) + 1)
        known = 100 * (1 - np.asarray([r["unknown"] for r in steps]))
        fail = [
            100 * np.sum(np.asarray(r["mass"])[np.asarray(r["known_m"]) <= data["goal_m"]]) for r in steps
        ]
        ax.plot(x, known, "o-", color=BLUE, ms=4.3, label="Finite ceiling")
        ax.plot(x, fail, "s--", color=GREEN, ms=4.3, label="At or below goal")
        ax.set(
            title=f"(a) Scene {ex['parent']} at the center", ylabel="Mass in upper law (%)", ylim=(-3, 104)
        )
        _legend(ax, 2, -0.22)
        for key, color, fmt, label in (("cantelli", GREY, "s--", "Cantelli"), ("cone", RUST, "o-", "Cone")):
            # None means unbounded. A zero bound rules out every positive score.
            bx.plot(x, [v[key] for v in steps], fmt, color=color, ms=4.5, label=label)
        bx.axhline(ex["cutoff"], lw=1.3, color=INK, ls=":", label="Cutoff")
        bx.set(title=f"(b) Stop after {used} of {len(x)} worlds", ylabel="Upper bound on positive margin")
        if bx.get_ylim()[1] > 5 * ex["cutoff"]:
            bx.set_yscale("symlog", linthresh=1)
            bx.set_yticks([0, 1, 2, 5, 10], ["0", "1", "2", "5", "10"])
        for axis in (ax, bx):
            axis.set(xlabel="Worlds evaluated at center", xticks=x, xlim=(0.8, len(x) + 0.2))
            axis.axvspan(used + 0.5, len(x) + 0.25, color="#eff1f3", zorder=0)
            axis.grid(axis="y")
        _legend(bx, 3, -0.22)
    else:
        fig, cx = plt.subplots(figsize=(5.3, 4), layout="constrained")
    runs = [s for r in data["rows"] for s in r["runs"]]
    counts = {
        "Offsets": [s["offset_calls"] for s in runs],
        "Cantelli": [len(s["cantelli"]["queried"]) for s in runs],
        "Cone": [len(s["cone"]["queried"]) for s in runs],
    }
    upper = max(map(max, counts.values()))
    for label, color, ls in (("Offsets", BLUE, ":"), ("Cantelli", GREY, "--"), ("Cone", RUST, "-")):
        # Include both endpoints and every jump, including repeated path counts.
        grid = np.unique([1, *counts[label], upper])
        cdf = np.searchsorted(sorted(counts[label]), grid, side="right") / len(runs)
        cx.step(grid, cdf, color=color, ls=ls, where="post", label=label)
    cx.set(
        title=f"{'(c) ' if ex else ''}{len(runs):,} matched decisions",
        ylabel="Fraction of decisions",
        xscale="log",
        xlabel="Simulated forecast paths",
        ylim=(-0.03, 1.03),
    )
    lower = min(4, min(map(min, counts.values())))
    ticks = [2**i for i in range(upper.bit_length()) if 2**i >= lower]
    cx.set_xticks(ticks, list(map(str, ticks)))
    cx.set_xlim(lower, upper * 1.08)
    cx.grid(axis="y")
    _legend(cx, 3, -0.22)
    save(fig, root, "sparse-search")
    return ["sparse-search"]


def budget(data, root):
    """Separate a cohort quota from a single-scene false-proposal budget."""
    from .factor_figures import _paired

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.5, 3.9), layout="constrained")
    stats, cfg = data["summary"], data["protocol"]
    quota = {k: np.mean(v, axis=0) for k, v in stats["quota"].items()}
    volume = np.arange(1, len(quota["margin"]) + 1) * len(cfg["sizes"])
    ax.axhline(0, color=GREY, lw=1.1, ls=":")
    for key, label, color, ls in (("pass", "Pass mass", BLUE, "--"), ("gain", "With gain", GREEN, "-")):
        ax.step(volume, quota[key] - quota["margin"], where="post", color=color, ls=ls, lw=1.3, label=label)
    ax.set(
        title="(a) Same verification quota",
        xlabel="Verifications across all sizes",
        ylabel="Extra repairs vs. margin",
        xlim=(0, volume[-1]),
    )
    ax.grid(axis="y")
    _legend(ax, y=-0.23)
    labels = ["Original", *(f"{100 * b['alpha']:g}%" for b in stats["budgets"])]
    arms = [stats["original"], *(b["arms"]["margin"] for b in stats["budgets"])]
    _paired(
        bx,
        labels,
        [s["robust"] for s in arms],
        [s["proposed"] for s in arms],
        ("Verified", "Proposed"),
        colors=(GREEN, INK),
    )
    bx.set(
        title="(b) False-proposal budget", xlabel=f"Count per {len(data['rows'])} failures", xlim=(0, None)
    )
    _legend(bx, y=-0.23)
    for j, s in enumerate(arms):
        joint = 100 * s["failed_robust"] / len(data["rows"])
        cx.plot(joint, j, "o", color=BLUE, ms=5, label="All failures" if not j else None)
        if s["risk"] is not None:
            cx.hlines(j, *np.multiply(s["risk_ci95"], 100), color=RUST, lw=1.5)
            cx.plot(100 * s["risk"], j, "s", color=RUST, ms=5, label="Proposals only" if not j else None)
    cx.set(
        title="(c) Same errors, different bases",
        xlabel="False proposals (%)",
        yticks=np.arange(len(arms)),
        yticklabels=labels,
        ylim=bx.get_ylim(),
        xlim=(0, None),
    )
    cx.grid(axis="x")
    _legend(cx, y=-0.23)
    save(fig, root, "rank-budget")
    return ["rank-budget"]


def confirm_margin(data, root):
    """Compare thresholds, measured checks and incremental verified and failed edits."""
    from .factor_figures import _intervals, _paired

    cfg, stats = data["protocol"], data["summary"]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(13.4, 4), layout="constrained")
    keys = [(n, seed) for n in cfg["sizes"] for seed in cfg["seeds"]]
    cuts = [cfg["cutoffs"][f"{n}/{s}"] for n, s in keys]
    _paired(
        ax,
        [f"{n} disks · {s}" for n, s in keys],
        [v["budget"] for v in cuts],
        [v["original"] for v in cuts],
        (f"{100 * cfg['false_budget']:g}% budget", "Original"),
        colors=(BLUE, GREY),
    )
    ax.set(title="(a) Frozen cutoffs by seed", xlabel="Standardized margin", xlim=(0, None))
    _legend(ax, y=-0.23)
    goal = 1000 * cfg["goal_m"]
    rates = cfg["reference_hz"]
    for axis in (bx.axhline, bx.axvline):
        axis(goal, color=INK, ls=":", lw=1.1)
    for prior, label, color, marker in ((True, "Both rules", GREY, "o"), (False, "Added", BLUE, "^")):
        points = []
        for row in data["rows"]:
            first = row["runs"][0]
            if first["budget"] and first["original"] == prior:
                travel = row["checks"][str(first["selection"])]["travel_m"]
                points.append(1000 * np.min(travel, axis=1))
        if points:
            bx.scatter(*np.asarray(points).T, c=color, marker=marker, s=30, ec="white", lw=0.55, label=label)
    end = max(bx.get_xlim()[1], bx.get_ylim()[1])
    bx.fill_between([goal, end], goal, end, color=GREEN, alpha=0.1, lw=0, zorder=0)
    bx.set(
        title=f"(b) Minimum over offsets · seed {cfg['seeds'][0]}",
        xlabel=f"{rates[0]:,} Hz (mm)",
        ylabel=f"{rates[1]:,} Hz (mm)",
        xlim=(0, end),
        ylim=(0, end),
    )
    _legend(bx, y=-0.23)
    _intervals(cx, [("verified_pp", "Verified", GREEN), ("false_pp", "Failed", RUST)], stats, reference=0)
    cx.set(title=f"(c) Extra edits on {stats['parents']} scenes", xlabel="Change per 100 initial failures")
    cx.text(0.5, -0.26, "Paired 95% intervals", ha="center", transform=cx.transAxes, color=INK, fontsize=11)
    save(fig, root, "rank-confirmation")
    return ["rank-confirmation"]
