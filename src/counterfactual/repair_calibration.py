"""Split conformal bounds on a fixed selected command or on the entire edit menu."""

from collections import defaultdict

import numpy as np

from .edit_manifold import calibrate_conformal


def rank_commands(commands, prediction, goal):
    """Return the fixed joint and simultaneous rankings without any reference outcomes."""
    mu, sd = np.asarray(prediction["point_mean"]), np.asarray(prediction["point_sd"])
    z = (mu - goal) / sd
    point = [float(z[a:b].min()) for a, b in (c["span"] for c in commands)]
    joint = (np.asarray(prediction["joint_mean"]) - goal) / prediction["joint_sd"]
    cheapest = sorted(range(len(commands)), key=lambda i: (commands[i]["cost"], commands[i]["label"]))
    return {
        "order": cheapest,
        "point": point,
        "joint": joint.tolist(),
        "best_point": max(cheapest, key=point.__getitem__),
        "best_joint": max(cheapest, key=joint.__getitem__),
        "nominal": next((i for i in cheapest if mu[commands[i]["span"][0]] >= goal), None),
    }


def select_commands(ranking, bounds):
    """The selected arm fixes one command before checking its calibrated bound."""
    joint = ranking["best_joint"]
    return {
        "nominal": ranking["nominal"],
        "joint": joint if ranking["joint"][joint] >= 0 else None,
        "selected": joint if ranking["joint"][joint] >= bounds["selected"] else None,
        "simultaneous": next(
            (i for i in ranking["order"] if ranking["point"][i] >= bounds["simultaneous"]), None
        ),
    }


def calibration_scores(row, prediction, ranking):
    truth = np.min(row["truth_m"], axis=0)
    j = ranking["best_joint"]
    a, b = row["commands"][j]["span"]
    scores = {
        "selected": float((prediction["joint_mean"][j] - truth[a:b].min()) / prediction["joint_sd"][j]),
        "simultaneous": float(np.max((prediction["point_mean"] - truth) / prediction["point_sd"])),
    }
    if "path_score" in prediction:
        scores["path"] = prediction["path_score"]
    return scores


def fit_bounds(rows, cfg):
    """One independent calibration score per eligible parent, seed, size and rule."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for seed, methods in row["predictions"].items():
            for arm, prediction in methods.items():
                ranking = rank_commands(row["commands"], prediction, cfg["goal_m"])
                values = calibration_scores(row, prediction, ranking)
                for rule, value in values.items():
                    groups[f"{row['n']}/{seed}/{arm}"][rule].append(value)
    out = {}
    for key, scores in groups.items():
        out[key] = {}
        for rule, values in scores.items():
            q, rank = calibrate_conformal(values, cfg["alpha"])
            out[key].update(rank=rank, parents=len(values))
            out[key][rule] = max(0, q)
    return out


def _status(choice, labels):
    if choice is None:
        return [0, 0, 0]
    return [1, int(labels[choice]["center"]), int(labels[choice]["robust"])]


def _stratified_draws(rows, draws):
    rng = np.random.default_rng(93150)
    sizes = np.array([r["n"] for r in rows])
    groups = [np.flatnonzero(sizes == n) for n in sorted(set(sizes))]
    return np.column_stack([rng.choice(g, (draws, len(g)), replace=True) for g in groups])


def _interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def _decision_summary(status, indices):
    # Shape (parents, fixed seeds, proposed / center / robust).
    per_seed = status.sum(0)
    per_parent = status.mean(1)
    totals = per_parent.sum(0)
    draws = per_parent[indices].sum(1)
    available = draws[:, 0] > 0
    proposed, centers, robust = totals.tolist()
    return {
        "proposed": proposed,
        "center": centers,
        "robust": robust,
        "failed_center": proposed - centers,
        "failed_robust": proposed - robust,
        "abstained": len(status) - proposed,
        "per_seed": per_seed.tolist(),
        "coverage": proposed / len(status),
        "yield": robust / len(status),
        "yield_ci95": _interval(draws[:, 2] / len(status)),
        "risk": 1 - robust / proposed if proposed else None,
        "risk_ci95": _interval(1 - draws[available, 2] / draws[available, 0]) if proposed else None,
    }


def _quota_comparison(rows, arm, cfg):
    """Independent of labels, take the top k parents per size and fixed seed.

    This diagnostic compares rankings at the same volume. It is separate from
    both deployable calibrated policies.
    """
    counts = []
    for fraction in cfg["quota_fractions"]:
        k = max(1, round(cfg["failures_per_size"] * fraction))
        result = {"proposed": k * len(cfg["sizes"])}
        for rule in ("point", "joint"):
            successes = []
            for seed in cfg["seeds"]:
                total = 0
                for n in cfg["sizes"]:
                    subset = [r for r in rows if r["n"] == n]

                    def key(row, seed=seed, rule=rule):
                        trial = row["runs"][str(seed)][arm]
                        return -trial[rule + "_score"], row["parent"]

                    for row in sorted(subset, key=key)[:k]:
                        choice = row["runs"][str(seed)][arm]["best_" + rule]
                        total += row["labels"][choice]["robust"]
                successes.append(total)
            result[rule] = successes
        counts.append(result)
    return counts


def evaluate(rows, bounds, cfg):
    """Measure marginal coverage, proposal coverage and conditional failure separately."""
    goal = cfg["goal_m"]
    records = []
    stats, covered, radii, latency, command_errors = (defaultdict(list) for _ in range(5))
    for row in rows:
        truth = np.asarray(row["truth_m"])
        labels = []
        for command in row["commands"]:
            a, b = command["span"]
            labels.append(
                {
                    **command,
                    "center": bool(truth[:, a].min() >= goal),
                    "robust": bool(truth[:, a:b].min() >= goal),
                    "center_m": truth[:, a].tolist(),
                    "worst_m": float(truth[:, a:b].min()),
                }
            )
        runs = {}
        for seed, methods in row["predictions"].items():
            runs[seed] = {}
            for arm, pred in methods.items():
                q = bounds[f"{row['n']}/{seed}/{arm}"]
                ranking = rank_commands(row["commands"], pred, goal)
                choices = select_commands(ranking, q)
                scores = calibration_scores(row, pred, ranking)
                for rule, score in scores.items():
                    covered[f"{arm}/{rule}"].append(score <= q[rule])
                if "path" in q:
                    radii[arm].append(q["path"] * pred["median_spread_m"])
                latency[arm].append(row["probe_ms"] + pred["forecast_ms"])
                j = ranking["best_joint"]
                command_errors[arm].append(abs(pred["joint_mean"][j] - labels[j]["worst_m"]))
                for rule, index in choices.items():
                    stats[f"{arm}/{rule}"].append(_status(index, labels))
                runs[seed][arm] = {
                    "choices": choices,
                    "best_point": ranking["best_point"],
                    "best_joint": j,
                    "joint_score": ranking["joint"][j],
                    "point_score": ranking["point"][ranking["best_point"]],
                    "joint_lower_m": pred["joint_mean"][j] - q["selected"] * pred["joint_sd"][j],
                    "scores": scores,
                }
        records.append(
            {
                "parent": row["parent"],
                "n": row["n"],
                "probe": row["probe"],
                "labels": labels,
                "runs": runs,
                "initial_m": row["initial_m"],
                "offsets": truth.shape[1],
                "probe_actions": row["probe_actions"],
            }
        )
    indices = _stratified_draws(records, cfg["bootstrap_draws"])
    status = {k: np.asarray(v).reshape(len(rows), len(cfg["seeds"]), 3) for k, v in stats.items()}
    comparisons = {}
    for arm in latency:
        pairs = [(f"{arm}/selected", f"{arm}/simultaneous")]
        if arm != "edge":
            pairs.extend((f"{arm}/{rule}", f"edge/{rule}") for rule in ("joint", "nominal", "selected"))
        for a, b in pairs:
            difference = (status[a][:, :, 2] - status[b][:, :, 2]).mean(1)
            comparisons[f"{a}-{b}"] = {
                "mean": float(difference.mean()),
                "ci95": _interval(difference[indices].mean(1)),
            }
    return {
        "parents": len(records),
        "solvable": sum(any(c["robust"] for c in row["labels"]) for row in records),
        "coverage": {k: float(np.mean(v)) for k, v in covered.items()},
        "path_radius_m": {k: float(np.median(v)) for k, v in radii.items()},
        "median_ms": {k: float(np.median(v)) for k, v in latency.items()},
        "selected_mae_mm": {k: float(np.mean(v) * 1000) for k, v in command_errors.items()},
        "decisions": {k: _decision_summary(v, indices) for k, v in status.items()},
        "paired_yield": comparisons,
        "quotas": {k: _quota_comparison(records, k, cfg) for k in latency},
        "rows": records,
    }
