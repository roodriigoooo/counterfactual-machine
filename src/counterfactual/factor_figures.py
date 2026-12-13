"""Regenerate contact-inference figures using only the adjacent study records."""

import json
from functools import cache

import numpy as np

from .figures import BLUE, GREEN, GREY, ORANGE, RUST, Circle, plt, save, style

INK = "#38404a"


def _paired(ax, names, x1, x2, labels, *, colors=(BLUE, GREEN)):
    y = np.arange(len(names))
    ax.hlines(y, x1, x2, color="#bdc6cc", lw=1.25)
    for x, color, marker, lab in zip((x1, x2), colors, ("o", "s"), labels, strict=True):
        ax.plot(x, y, marker, color=color, label=lab, ms=5.7, mec="white", mew=0.45)
    ax.set(yticks=y, yticklabels=names, ylim=(len(y) - 0.5, -0.5))
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def routes(data, root):
    rows = data["rows"]
    failures = [r for r in rows if r["outcome"] == "center_failure"]

    def mismatch(row):
        delta = row["graph"]["routes"][0]["first_difference"]
        return "same" if delta is None else ("first" if delta["index"] == 0 else "later")

    failures.sort(key=lambda r: (mismatch(r), r["parent"]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    labels = [f"{r['parent']}   {mismatch(r)}" for r in failures]
    reference = [r["reference_mm"][0] for r in failures]
    forecasts = [r["graph"]["mean_mm"] for r in failures]
    _paired(ax, labels, reference, forecasts, ("Measured", "Forecast"), colors=(INK, RUST))
    ax.axvline(data["goal_m"] * 1000, color=GREY, ls=":", lw=1.2)
    ax.set(xlabel="Receiver excursion at command center (mm)", title="(a) First disagreement in pair order")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=0.9)

    arms = [
        ("graph", "Frozen forecast"),
        ("graph_uncompressed", "All 24 particles"),
        ("mass_ratios", "True masses"),
        ("receiver_material", "True receiver materials"),
        ("environment", "True gravity and drag"),
        ("striker_material", "True striker material"),
        ("launch_block", "Both launch terms"),
    ]

    def error(group, key):
        return np.mean(
            [
                abs((r[key] if key in r else r["restored"][key])["mean_mm"] - r["reference_mm"][0])
                for r in group
            ]
        )

    _paired(
        bx,
        [name for _, name in arms],
        [error(rows, key) for key, _ in arms],
        [error(failures, key) for key, _ in arms],
        (f"All proposals ({len(rows)})", f"Missed centers ({len(failures)})"),
        colors=(BLUE, RUST),
    )
    bx.set(
        xlim=(0, None),
        xlabel="Mean absolute error in excursion (mm)",
        title="(b) Restoring hidden parameters",
    )
    bx.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=0.9, columnspacing=1.2)
    save(fig, root, "repair-routes")
    return ["repair-routes"]


def launch(data, root):
    one, two = (data["summary"][key] for key in ("1", "2"))
    names = ["Gravity scale", "Air drag", "Restitution", "Friction"]
    spans = np.array(
        [np.ptp(data["prior"][k]) for k in ("gravity_scale", "air_drag", "restitution", "friction")]
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.8, 3.15), layout="constrained")
    labels = ("One drop", "Two drops")
    _paired(ax, names, 100 * np.array(one["mae"]) / spans, 100 * np.array(two["mae"]) / spans, labels)
    ax.set(
        xlim=(0, None),
        xlabel="Mean absolute error (% of prior range)",
        title="(a) What a second drop resolves",
    )
    ax.legend(loc="upper right", handlelength=1)
    _paired(bx, names, 100 * np.array(one["coverage90"]), 100 * np.array(two["coverage90"]), labels)
    bx.axvline(90, color=GREY, ls=":", lw=1.3)
    bx.set(xlim=(79, 94), xlabel="Coverage of central 90% interval (%)", title="(b) Uncalibrated uncertainty")
    save(fig, root, "launch-check")
    return ["launch-check"]


def example(data, root):
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.0, 3.65), layout="constrained", width_ratios=[1.1, 1, 1]
    )
    styles = [(BLUE, "-", "One drop"), (RUST, "--", "Two drops")]
    grid = np.asarray(data["grid"])
    cx.plot(grid, (grid - grid[0]) / np.ptp(grid), ls=":", color=GREY, lw=1.3, label="Prior")
    for i, (color, ls, label) in enumerate(styles):
        track = data["tracks"][i]
        xy = np.array(track["xy"])
        bump = Circle(track["position"], track["radius"], ec=color, facecolor="none", ls=ls, lw=1.5)
        ax.add_patch(bump)
        title = "Original" if i == 0 else f"Bumper {track['dy_mm']:+.0f} mm up"
        ax.plot(*xy.T, ls=ls, marker="." if i == 0 else "x", ms=3.6, lw=1.15, color=color, label=title)
        e, mu = np.array(data["samples"][i]).T
        bx.scatter(e, mu, s=4.2, alpha=0.26, linewidths=0, color=color, marker="o" if i == 0 else "s")
        cx.plot(grid, data["friction_cdf"][i], ls=ls, color=color, label=label)
    ax.set(
        aspect="equal", xlabel="Horizontal position (m)", ylabel="Height (m)", title="(a) Two noisy releases"
    )
    ax.legend(loc="upper right", fontsize=10.2, handlelength=1.4, borderaxespad=0.1)
    bx.scatter(data["restitution"], data["truth"], s=75, marker="*", c=INK, label="True material", zorder=4)
    bx.set(xlabel="Striker restitution", ylabel="Striker friction", title="(b) Coupled material estimates")
    bx.legend(loc="upper left", fontsize=10.5, handlelength=0.9)
    cx.axvline(data["truth"], ls=":", lw=1.2, color=INK)
    cx.set(
        xlabel="Striker friction",
        ylabel="Cumulative probability",
        title="(c) Marginal friction estimate",
        ylim=(-0.025, 1.04),
    )
    cx.legend(loc="lower right", fontsize=11)
    for axis in (ax, bx, cx):
        axis.set_axisbelow(True)
        axis.grid()
    save(fig, root, "friction-identification")
    return ["friction-identification"]


def _intervals(ax, arms, summaries, key=None, *, reference=None):
    rows = [
        (label, summaries[arm] if key is None else summaries[arm][key], color)
        for arm, label, color in arms
        if arm in summaries
    ]
    for i, (_, row, color) in enumerate(rows):
        a, b = row["ci95"]
        ax.plot([a, b], [i, i], color=color, lw=1.6)
        ax.plot(row["mean"], i, "o", ms=5.4, color=color)
    if reference is not None:
        ax.axvline(reference, color=GREY, ls=":", lw=1.35)
    ax.set(
        yticks=np.arange(len(rows)), yticklabels=[label for label, *_ in rows], ylim=(len(rows) - 0.45, -0.55)
    )
    ax.grid(axis="x")


def forecasts(data, root):
    summary = data["summary"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", width_ratios=[1.05, 1])
    groups = sorted({r["n"] for r in data["rows"]})
    for arm, name, color, ls, marker in [
        ("graph_smc", "Graph + SMC", GREY, "--", "o"),
        ("prior_is", "Prior + IS", ORANGE, "-.", "d"),
        ("launch", "Launch", BLUE, ":", "s"),
        ("edge", "Launch + edge", GREEN, "--", "^"),
        ("launch_is", "Launch + IS", RUST, "-", "o"),
    ]:
        means = []
        for n in groups:
            means.append(
                np.mean(
                    [
                        trial["arms"][arm]["rmse_mm"]
                        for row in data["rows"]
                        if row["n"] == n
                        for trial in row["runs"].values()
                    ]
                )
            )
        ax.plot(groups, means, label=name, color=color, ls=ls, marker=marker, ms=5.1)
    ax.set(
        xticks=groups,
        xlabel="Disks in evaluation scene",
        ylabel="Mean path RMSE (mm)",
        title="(a) Forecasts on unseen body counts",
    )
    ax.grid(axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        handlelength=1.6,
        columnspacing=1,
        fontsize=10.5,
    )
    _intervals(
        bx,
        [
            ("momentum-launch", "Momentum − launch", BLUE),
            ("edge-launch", "Edge − launch", GREEN),
            ("edge-momentum", "Edge − momentum", GREEN),
            ("adversarial-edge", "Adversarial − edge", ORANGE),
            ("edge_is-launch_is", "Edge IS − launch IS", RUST),
            ("adversarial_is-edge_is", "Adversarial IS − edge IS", ORANGE),
        ],
        summary["paired"],
        "rmse_mm",
        reference=0,
    )
    bx.set(xlabel="Paired change in path RMSE (mm)", title="(b) What does the edge add?")
    bx.text(
        0.5,
        -0.24,
        "Negative favors the first method",
        transform=bx.transAxes,
        ha="center",
        color=INK,
        fontsize=11,
    )
    save(fig, root, "factor-forecasts")
    names = ["factor-forecasts"]
    if "edge_nll" not in summary:
        return names

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.1, 3.4), layout="constrained", width_ratios=[1, 1, 1])
    heads = [
        ("prior", "Prior", GREY),
        ("momentum", "Momentum", BLUE),
        ("edge", "Edge", GREEN),
        ("adversarial", "Adversarial", RUST),
    ]
    _intervals(ax, heads, summary["edge_nll"])
    ax.set(xlabel="Mean log loss (nats)", title="(a) Contacted pairs")
    labels = ("Contacted", "No direct contact")
    arms = [
        ("launch", "Launch"),
        ("momentum", "Momentum"),
        ("edge", "Edge"),
        ("adversarial", "Adversarial"),
        ("launch_is", "Launch IS"),
        ("edge_is", "Edge IS"),
    ]
    for axis, metric, factor in [(bx, "crps", 1), (cx, "coverage", 100)]:
        _paired(
            axis,
            [name for _, name in arms],
            *[
                [factor * summary["arms"][arm][f"{group}_{metric}"]["mean"] for arm, _ in arms]
                for group in ("contact", "unseen")
            ],
            labels,
        )
    bx.set(xlabel="Mean CRPS on log mass ratio", title="(b) Joint draws")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), ncol=2, fontsize=10.5, handlelength=0.8)
    cx.axvline(90, color=GREY, ls=":", lw=1.25)
    cx.set(xlabel="Central 90% coverage (%)", title="(c) Before calibration")
    save(fig, root, "mass-contrasts")
    return names + ["mass-contrasts"]


@cache
def renderers():
    """Keep CLI dispatch and the individual study renderers in one registry."""
    from .decision_figures import demo, examples, policy_audit, repairs, speed
    from .diagnostic_figures import contact_replay
    from .predictive_figures import confirmation, integration, weights
    from .rank_figures import (
        budget,
        confirm_margin,
        ranked_demo,
        response_ranks,
        route_decisions,
        search_audit,
        sensitivity,
        sparse,
        support,
        timing,
    )
    from .response_figures import (
        continuation,
        opportunity,
        response,
        route_example,
        sensor,
    )

    return {
        "calibration-sensitivity-v1": sensitivity,
        "ranked-repair-v1": ranked_demo,
        "ranked-repair-v2": ranked_demo,
        "response-ranks-v1": response_ranks,
        "response-support-v1": support,
        "route-decisions-v1": route_decisions,
        "rank-search-audit-v1": search_audit,
        "sparse-audit-v1": sparse,
        "rank-timing-v1": timing,
        "rank-budget-v1": budget,
        "rank-confirmation-v1": confirm_margin,
        "contact-replay-v1": contact_replay,
        "receiver-bias-v1": sensor,
        "receiver-sensor-v1": sensor,
        "contact-continuation-law-v1": continuation,
        "route-example-v1": route_example,
        "contact-opportunity-v1": opportunity,
        "paired-response-v1": response,
        "launch-integration-v1": integration,
        "predictive-weights-v1": weights,
        "edge-confirmation-v1": confirmation,
        "factor-repairs-v1": repairs,
        "lazy-repair-v1": speed,
        "repair-examples-v1": examples,
        "launch-repair-demo-v1": demo,
        "policy-audit-v1": policy_audit,
        "repair-routes-v1": routes,
        "launch-check-v1": launch,
        "launch-example-v1": example,
        "collision-factors-v1": forecasts,
    }


def draw(root):
    kind = json.loads((root / "report-kind.json").read_text())["kind"]
    data = json.loads((root / "results.json").read_text())
    style()
    return {"figures": renderers()[kind](data, root)}
