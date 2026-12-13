"""Separate decision yield, risk, computational savings and individual cases."""

import numpy as np

from .factor_figures import INK, _intervals, _paired
from .figures import BLUE, GREEN, GREY, ORANGE, RUST, Circle, plt, save

METHODS = [
    ("graph_smc", "Graph + SMC", GREY),
    ("launch", "Launch", ORANGE),
    ("edge", "Edge", BLUE),
    ("adjusted", "Adjusted edge", GREEN),
    ("launch_is", "Launch IS", RUST),
]


def repairs(data, root):
    fig, (ax, bx, cx) = plt.subplots(
        1, 3, figsize=(12.9, 3.45), layout="constrained", width_ratios=[1, 1, 1.15]
    )
    names = [name for _, name, _ in METHODS]
    for axis, rule, title in [
        (ax, "joint", "(a) Before calibration"),
        (bx, "selected", "(b) Selected bound"),
    ]:
        records = [data["decisions"][arm + "/" + rule] for arm, _, _ in METHODS]
        _paired(
            axis,
            names,
            [v["robust"] for v in records],
            [v["proposed"] for v in records],
            ("Verified", "Proposed"),
            colors=(GREEN, INK),
        )
        axis.set(
            xlabel=f"Count per {data['parents']} failures",
            title=title,
            xlim=(-2 if axis == ax else -0.6, None),
        )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        columnspacing=1.15,
        handlelength=0.9,
        fontsize=10.8,
    )
    gains = {}
    for arm, _, _ in METHODS:
        key = f"{arm}/selected-{arm}/simultaneous"
        record = data["paired_yield"][key]
        gains[arm] = {"mean": 100 * record["mean"], "ci95": np.array(record["ci95"]) * 100}
    _intervals(cx, METHODS, gains, reference=0)
    cx.set(xlabel="Change in robust yield (pp)", title="(c) Selected minus simultaneous")
    save(fig, root, "factor-repairs")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.8, 3.95), layout="constrained")
    for idx, (arm, label, color) in enumerate(METHODS):
        points = data["quotas"][arm]
        count = np.array([p["proposed"] for p in points])
        risk = 1 - np.mean([p["joint"] for p in points], axis=1) / count
        ax.plot(
            100 * count / data["parents"],
            risk * 100,
            ls=("-", "--", "-.", ":", "-")[idx],
            marker=("x", "s", "^", "D", "o")[idx],
            color=color,
            label=label,
        )
    ax.set(
        xlabel="Proposal quota (% of initial failures)",
        ylabel="Failed tolerance checks (%)",
        title="(a) Equal proposal volumes",
        ylim=(0, 105),
    )
    ax.grid(axis="y")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        columnspacing=1,
        handlelength=1.5,
        fontsize=10.3,
    )
    for i, (arm, _, _) in enumerate(METHODS):
        record = data["decisions"][arm + "/selected"]
        y = 100 * (1 - data["coverage"][arm + "/selected"])
        if record["risk"] is not None:
            lo, hi = 100 * np.array(record["risk_ci95"])
            bx.plot([lo, hi], [i - 0.09, i - 0.09], color=RUST, lw=1.55)
            bx.plot(
                record["risk"] * 100,
                i - 0.09,
                "s",
                ms=5,
                color=RUST,
                label="Among proposals" if i == 0 else None,
            )
        bx.plot(y, i + 0.09, "o", color=BLUE, ms=5, label="Bound misses" if i == 0 else None)
    bx.axvline(10, color=GREY, ls=":", lw=1.2)
    bx.set(
        yticks=range(len(names)),
        yticklabels=names,
        ylim=(len(names) - 0.5, -0.5),
        xlim=(-2, 102),
        xlabel="Failure rate (%)",
        title="(b) What the 90% bound covers",
    )
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, handlelength=1, fontsize=10.7)
    bx.grid(axis="x")
    save(fig, root, "repair-risk")
    return ["factor-repairs", "repair-risk"]


def speed(data, root):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.25, 3.95), layout="constrained")
    rows = data["bench"]
    for n in sorted({r["n"] for r in rows}):
        subset = [r for r in rows if r["n"] == n]
        for key, lab, color, marker, offset in [
            ("full", "Full grid", GREY, "o", -0.20),
            ("mean", "Mean bound", BLUE, "s", 0),
            ("dual", "Dual bound", GREEN, "^", 0.20),
        ]:
            y = np.array([r[key] for r in subset])
            x = n + offset
            ax.plot(x + np.linspace(-0.044, 0.044, len(y)), np.sort(y), marker, color=color, alpha=0.34, ms=4)
            ax.hlines(
                np.median(y),
                x - 0.078,
                x + 0.078,
                color=color,
                lw=2.4,
                label=lab if n == rows[0]["n"] else None,
            )
    ax.set(
        xticks=sorted({r["n"] for r in rows}),
        xlabel="Disks in scene",
        ylabel="Offsets evaluated",
        title="(a) Same choice, fewer simulations",
    )
    ax.legend(
        ncol=3, handlelength=1, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1, fontsize=10.5
    )
    ax.grid(axis="y")
    x = np.array([r["ms"]["full"] / 1000 for r in rows])
    y = np.array([r["ms"]["lazy"] / 1000 for r in rows])
    proposed = np.array([r["decision"] is not None for r in rows])
    upper = max(x) * 1.07
    bx.plot([0, upper], [0, upper / 5], ls=":", color=GREY, lw=1.4)
    bx.text(upper * 0.92, upper * 0.2, "5×", ha="right", color=INK, fontsize=11)
    for mask, lab, c, m in [(~proposed, "Abstained", BLUE, "o"), (proposed, "Proposed", RUST, "s")]:
        bx.plot(x[mask], y[mask], m, color=c, label=f"{lab} ({sum(mask)})", mec="white", mew=0.45, ms=5.8)
    bx.set(
        xlim=(0, upper),
        ylim=(0, max(max(y) * 1.10, upper * 0.23)),
        xlabel="Full evaluation (s)",
        ylabel="Early exit (s)",
        title="(b) Paired time to score the edits",
    )
    bx.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=1, fontsize=10.5)
    bx.grid()
    save(fig, root, "lazy-repair")
    return ["lazy-repair"]


def _scene(ax, r):
    world = r["world"]
    for s in world["segments"]:
        ax.plot(*np.array([s["a"], s["b"]]).T, color="#b3b8bd", lw=2.3, solid_capstyle="round")
    for b in world["bumpers"]:
        ax.add_patch(Circle(b["position"], b["radius"], fc="#e6e8ea", ec=GREY, lw=1.05, zorder=4))
    shift = r["shifted"]
    ax.add_patch(Circle(shift["position"], shift["radius"], fc="none", ec=RUST, lw=1.65, zorder=5))
    for body in world["bodies"]:
        ax.add_patch(Circle(body["position"], body["radius"], fc="white", ec=INK, lw=0.95, zorder=4))
    ref = r["actual"]["1920"]
    original, edited = np.array(ref["original"]), np.array(ref["edited"])
    for i in range(r["n"]):
        if np.max(abs(original[:, i] - edited[:, i])) > 1e-6:
            ax.plot(*original[:, i].T, color=GREY, lw=1.3, alpha=0.9)
        ax.plot(
            *edited[:, i].T,
            color=BLUE if not i else GREEN,
            lw=1.35,
            label="Striker" if i == 0 else "Receivers" if i == 1 else None,
        )
    x, y = shift["position"]
    ax.annotate(
        "Bumper",
        xy=(x, y + 0.05),
        xytext=(0.66, 0.78) if x > 0 else (-0.60, 0.78),
        arrowprops={"arrowstyle": "->", "color": RUST, "lw": 0.9},
        ha="center",
        color=RUST,
        fontsize=10.8,
    )
    ax.set(xlim=(-0.99, 0.99), ylim=(-0.04, 1.09), aspect="equal", ylabel="Height (m)", yticks=[0, 0.5, 1.0])
    ax.tick_params(labelsize=10.3)


def examples(data, root):
    fig, axes = plt.subplots(2, 3, figsize=(13.1, 6.25), layout="constrained", width_ratios=[1.22, 1, 1])
    for i, r in enumerate(data["rows"]):
        ax, bx, cx = axes[i]
        _scene(ax, r)
        outcome = "Verified" if r["robust"] else "Missed"
        ax.set_title(f"({'ad'[i]}) {outcome} · scene {r['parent']}")
        for axis in (bx, cx):
            axis.axhline(1000 * data["goal_m"], ls=":", color=GREY, lw=1.2)
            axis.set_ylim(-12, 325)
            axis.grid(axis="y")
            axis.set_axisbelow(True)
        original = np.array(r["actual"]["1920"]["original_progress"]) * 1000
        t = np.arange(len(original)) / 60
        bx.plot(
            t,
            1000 * np.array(r["forecast_progress"][0]),
            ls="--",
            color=GREY,
            lw=1.7,
            label="Forecast, original",
        )
        bx.plot(
            t, 1000 * np.array(r["forecast_progress"][1]), ls="--", color=RUST, lw=1.7, label="Forecast, edit"
        )
        bx.plot(t, original, color=INK, lw=1.5, label="Original")
        bx.plot(
            t, 1000 * np.array(r["actual"]["1920"]["edited_progress"]), color=GREEN, lw=1.55, label="Edit"
        )
        bx.set(ylabel="Excursion (mm)", xlim=(0, 2))
        bx.text(0.04, 1000 * data["goal_m"] + 6, "Goal", color=INK, fontsize=10.2)
        if not r["actual"]["1920"]["changed"]:
            bx.text(0.04, 295, "Original and edit overlap", color=INK, fontsize=10.5)

        x = np.arange(len(r["offsets_mm"]))
        for hz, m, offset, c in [("1920", "o", -0.12, BLUE), ("3840", "s", 0.12, GREEN)]:
            cx.plot(
                x + offset, 1000 * np.array(r["actual"][hz]["travel_m"]), m, color=c, label=f"{hz} Hz", ms=4.6
            )
        cx.plot(x, 1000 * np.array(r["forecast_m"]), "^", color=RUST, ms=5, label="Forecast")
        cx.axhline(1000 * r["joint_lower_m"], color=RUST, lw=1.15, ls="--", label="Lower bound")
        ticks = ["Center", *(f"{dx:+d}, {dy:+d}" for dx, dy in r["offsets_mm"][1:])]
        cx.set(xticks=x, xticklabels=ticks, xlim=(-0.47, len(ticks) - 0.53))
        cx.tick_params(axis="x", labelsize=9.7)
        if i == 0:
            bx.set_title("(b) Removing a collision")
            cx.set_title("(c) Five execution checks")
        else:
            bx.set_title("(e) The edit changes nothing")
            cx.set_title("(f) A false acceptance")
            ax.set_xlabel("Horizontal position (m)")
            bx.set_xlabel("Elapsed time (s)")
            cx.set_xlabel("Horizontal, vertical offset (mm)")
    for axis in axes[1]:
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.25),
            fontsize=9.8,
            ncol=2,
            columnspacing=0.95,
            handlelength=1.5,
        )
    save(fig, root, "repair-examples")
    return ["repair-examples"]


def _action_name(edit):
    dx, dy = (round(1000 * edit[key]) for key in ("dx", "dy"))
    if edit["kind"] == "bumper_xy":
        index = int(edit["target_id"].split("_")[-1]) + 1
        return f"B{index} ({dx:+d}, {dy:+d}) mm"
    if edit["kind"] == "segment_pose":
        return f"Ramp {dx:+d} mm, {np.degrees(edit['dtheta']):+.1f}°"
    return f"({1000 * edit['dvx']:+.0f}, {1000 * edit['dvy']:+.0f}) mm/s"


def _playfield(ax, data):
    world = data["world"]
    xy = np.array(data.get("edited_xy", data["original_xy"])[0])
    edit = data.get("offsets", [None])[0]
    for segment in world["segments"]:
        a, b = np.array(segment["a"]), np.array(segment["b"])
        ax.plot(*np.stack([a, b]).T, lw=2, color="#abadb4", solid_capstyle="round")
        if edit and edit["target_id"] == segment["id"]:
            angle = edit["dtheta"]
            center = (a + b) / 2 + np.array([edit["dx"], edit["dy"]])
            vector = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ (
                (a - b) / 2
            )
            ax.plot(*np.stack([center + vector, center - vector]).T, lw=2, color=RUST)
    for b in world["bumpers"]:
        position = np.array(b["position"])
        ax.add_patch(Circle(position, b["radius"], fc="#e6e8ea", ec=GREY, lw=1))
        if edit and edit["target_id"] == b["id"]:
            shifted = position + np.array([edit["dx"], edit["dy"]])
            ax.add_patch(Circle(shifted, b["radius"], fc="none", ec=RUST, lw=1.5, zorder=4))
    for j, body in enumerate(world["bodies"]):
        ax.add_patch(Circle(body["position"], body["radius"], fc="white", ec=INK, lw=1, zorder=3))
        ax.plot(
            *xy[:, j].T,
            color=GREEN if j else BLUE,
            lw=1.4,
            label="Striker" if j == 0 else "Receivers" if j == 1 else None,
        )
    if edit and edit["kind"] == "launch_vel":
        v = np.array(world["bodies"][0]["velocity"]) + np.array([edit["dvx"], edit["dvy"]])
        ax.annotate(
            "", xy=xy[0, 0] + 0.16 * v, xytext=xy[0, 0], arrowprops={"arrowstyle": "->", "color": RUST}
        )
    ax.set(
        aspect="equal",
        xlabel="Horizontal position (m)",
        ylabel="Height (m)",
        xlim=(-0.985, 0.985),
        ylim=(-0.04, 1.13),
        xticks=[-0.8, -0.4, 0, 0.4, 0.8],
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handlelength=1.15, fontsize=10.2)


def demo(data, root):
    decision = data.get("decision")
    goal = 1000 * data["policy"]["goal_m"]
    fig, axes = plt.subplots(
        1, 3 if decision else 2, figsize=(13.3 if decision else 8.7, 4.0), layout="constrained"
    )
    ax, cx = axes[0], axes[-1]
    _playfield(ax, data)
    title = "Edited" if data["verifications"] else "Original"
    ax.set_title(f"(a) {title} · scene {data['parent']}")
    if decision:
        bx = axes[1]
        cmds = decision["commands"]
        selected = decision["selection"]
        x = np.asarray(decision["mean_m"], float) * 1000
        names = [_action_name(c["edit"]) for c in cmds]
        for i, c in enumerate(cmds):
            a, b = c["span"]
            color = GREEN if i == selected else BLUE
            corners = x[a + 1 : b]
            bx.plot(corners, np.full(len(corners), i), "|", ms=9, color=GREY, mew=1.2)
            bx.plot(x[a], i, "*" if i == selected else "o", color=color, ms=9.5 if i == selected else 4.5)
        line = decision["base_forecast_m"] * 1000
        bx.axvline(line, ls="--", lw=1.15, color=GREY, label="Original forecast")
        bx.axvline(goal, ls=":", color=INK, lw=1.3, label="Goal")
        bx.set(
            xlim=(-0.03 * max(goal, np.nanmax(x, initial=0)), None),
            yticks=range(len(names)),
            yticklabels=names,
            ylim=(len(names) - 0.4, -0.6),
            xlabel="Forecast excursion (mm)",
            title=f"(b) {len(decision['queried'])} of {len(x)} offsets evaluated",
        )
        bx.tick_params(axis="y", labelsize=10)
        bx.grid(axis="x")
        bx.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            fontsize=10.2,
            ncol=2,
            handlelength=1.15,
            columnspacing=1,
        )
    cx.axhline(goal, ls=":", color=INK, lw=1.3)
    if data["verifications"]:
        xs = np.arange(len(data["offsets"]))
        for i, (c, m) in enumerate(((BLUE, "o"), (GREEN, "s"))):
            cx.plot(
                xs + (i - 0.5) * 0.22,
                np.array(data["travel_m"][i]) * 1000,
                m,
                color=c,
                ms=4.8,
                label=f"{data['policy']['reference_hz'][i]} Hz",
            )
        cx.axhline(1000 * decision["lower_m"], ls="--", lw=1.5, color=RUST, label="Lower bound")
        first = data["offsets"][0]
        if first["kind"] == "segment_pose":
            ticks = ["Center", *(f"{i}" for i in xs[1:])]
            offset_name = "Command center and numbered corners"
        else:
            kx, ky, units = ("dx", "dy", "mm") if first["kind"] == "bumper_xy" else ("dvx", "dvy", "mm/s")
            ticks = [
                "Center",
                *[
                    f"{(e[kx] - first[kx]) * 1000:+.0f}, {(e[ky] - first[ky]) * 1000:+.0f}"
                    for e in data["offsets"][1:]
                ],
            ]
            offset_name = f"Horizontal, vertical offset ({units})"
        result = "Verified" if data["status"] == "verified" else "Failed"
        cx.set(
            title=f"(c) {result} · minimum {1000 * data['worst_m']:.1f} mm",
            xticks=xs,
            xticklabels=ticks,
            xlabel=offset_name,
            xlim=(-0.48, len(xs) - 0.52),
        )
        cx.tick_params(axis="x", labelsize=10)
    else:
        for xy, hz, c in zip(data["original_xy"], data["policy"]["reference_hz"], (BLUE, GREEN), strict=True):
            path = np.array(xy)[:, 1:]
            curve = np.maximum.accumulate(np.linalg.norm(path - path[:1], axis=-1), axis=0).mean(1)
            cx.plot(np.arange(len(curve)) / 60, curve * 1000, color=c, label=f"{hz} Hz")
        cx.set(
            title="(c) No edit cleared the bound"
            if decision
            else "(b) Goal already reached"
            if min(data["original_m"]) * 1000 >= goal
            else "(b) Reference rates disagree",
            xlabel="Elapsed time (s)",
        )
    cx.set(ylabel="Measured excursion (mm)", ylim=(0, cx.get_ylim()[1] * 1.08))
    cx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        fontsize=10.2,
        ncol=2,
        handlelength=1.15,
        columnspacing=1,
    )
    cx.grid(axis="y")
    save(fig, root, "repair")
    return ["repair"]


def policy_audit(data, root):
    rows = data["rows"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.3, 3.85), layout="constrained")
    for n, c, ls in [(4, BLUE, "-"), (5, ORANGE, "--"), (6, GREEN, "-.")]:
        times = np.sort([r["planning_ms"] / 1000 for r in rows if r["n"] == n])
        ax.step(
            times, np.arange(1, len(times) + 1) / len(times), where="post", color=c, ls=ls, label=f"{n} disks"
        )
    ax.grid(axis="y")
    ax.set(
        xlabel="Planning time (s)",
        ylabel="Fraction of initial failures",
        title="(a) From probing to a decision",
        xlim=(0, None),
    )
    ax.legend(loc="lower right", handlelength=1.65)
    accepted = [r for r in rows if r["selected"] is not None]
    x = np.array([r["forecast_gain_m"] for r in accepted]) * 1000
    y = np.array([r["actual_gain_m"] for r in accepted]) * 1000
    lo = min(0, x.min(), y.min())
    hi = max(x.max(), y.max()) * 1.05
    bx.plot([lo, hi], [lo, hi], ":", color=GREY, lw=1.1)
    bx.vlines(x, y.min(1), y.max(1), lw=1.15, color=GREY, zorder=1)
    for j, marker, c in [(0, "o", BLUE), (1, "s", GREEN)]:
        bx.plot(
            x,
            y[:, j],
            marker,
            color=c,
            ms=5.3 if j == 0 else 4.6,
            mew=1,
            mfc="white" if j else c,
            label=f"{(j + 1) * 1920} Hz",
        )
    missed = np.array([r["status"] == "missed" for r in accepted])
    bx.scatter(
        x[missed], y[missed].min(1), s=96, facecolors="none", edgecolors=RUST, label="Failed check", zorder=4
    )
    bx.set(
        xlabel="Forecast change at center (mm)",
        ylabel="Measured change (mm)",
        title="(b) Predicted and actual gains",
    )
    bx.grid()
    bx.set_axisbelow(True)
    bx.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        handlelength=0.9,
        columnspacing=1,
        fontsize=10.5,
    )
    save(fig, root, "policy-audit")
    return ["policy-audit"]
