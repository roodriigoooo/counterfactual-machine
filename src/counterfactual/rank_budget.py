"""Exploratory replay: change the acceptance statistic, never the ranked winner.

A false proposal spends one unit of budget, a missed numerical lower bound
on a successful edit spends none. The denominator is all initial failures,
not just proposals. No cutoffs from this replay enter the portable policy.
"""

import argparse
import json
from bisect import bisect_left
from pathlib import Path

import numpy as np

from .factor_repairs import _write
from .rank_policy import export
from .rank_study import _encode, _labels, _records, choose
from .repair_calibration import _decision_summary, _stratified_draws
from .response_bank import _digest
from .response_ranks import order_basis
from .response_study import _summary
from .route_screen import hashes

SCORES = ("margin", "pass", "gain")
BUDGETS = (0.01, 0.025, 0.05, 0.10)


def predict(commands, inputs, cfg, coefficient, j):
    """Score one blind winner. The gain test acts BEFORE taking order statistics."""
    goal = cfg["goal_m"]
    rep = _encode(commands, inputs, cfg, j)
    law = rep.predict(coefficient)
    choice = choose(commands, law, goal, cfg["spread_floor_m"])
    i = choice["winner"]
    # In a physically unchanged world neither forecast should vote for repair,
    # even if the original simulation already exceeds the goal. Rank the binary
    # events afresh: masking mass after ranking would depend on atom tie order.
    improves = rep.direct[i] > inputs["original"][j].mean(axis=1)
    passes = np.stack((rep.direct[i], rep.projection[i])) >= goal
    event = passes & improves
    basis = order_basis(event, rep.weights)
    rank_pass = np.einsum("wk,wkr->wr", event, basis).ravel()
    gain = rank_pass @ (rep.context[i] @ coefficient)
    # Collapse roundoff at unanimous votes. Break probability ties by margin.
    return {
        "winner": i,
        "margin": choice["z"],
        "pass": round(choice["pass_probability"][i], 12),
        "gain": round(float(gain), 12),
    }


def replay(root, cfg, policy, split, recorded):
    rows = []
    for (case, info, inputs), saved in zip(_records(root, cfg, split), recorded, strict=True):
        if any(info[k] != saved[k] for k in ("parent", "n", "inputs_sha256", "labels_sha256")):
            raise ValueError("Mismatched ranked simulation bank")
        commands = info["commands"]
        runs = [predict(commands, inputs, cfg, policy["coefficient"], j) for j in range(len(cfg["seeds"]))]
        truth = _labels(root, split, case, info)["truth_m"]
        for seed, run in zip(cfg["seeds"], runs, strict=True):
            ref = saved["runs"][str(seed)]["arms"]["conditional"]
            if run["winner"] != ref["winner"] or abs(run["margin"] - ref["z"]) > 1e-10:
                raise ArithmeticError("Replay changed the blind winner or score")
            a, b = commands[run["winner"]]["span"]
            run["center"] = bool(truth[:, a].min() >= cfg["goal_m"])
            run["robust"] = bool(truth[:, a:b].min() >= cfg["goal_m"])
        rows.append({"parent": info["parent"], "n": info["n"], "runs": runs})
    return rows


def score(run, method):
    return run[method], run["margin"]


def false_ranks(calibration, evaluation, cfg):
    """One plus the count of failed calibration winners scoring at least as high.

    On a false proposal this is the test point's conservative descending rank
    if successes are assigned minus infinity. Exact ties count against offering.
    """
    ids = [r["parent"] for r in calibration + evaluation]
    if len(set(ids)) != len(ids):
        raise ValueError("Require disjoint and unique calibration and evaluation parents")
    for n in cfg["sizes"]:
        cal = [r for r in calibration if r["n"] == n]
        test = [r for r in evaluation if r["n"] == n]
        if len(cal) != cfg["failures_per_size"] or len(test) != len(cal):
            raise ValueError("Expected complete size strata")
        for j in range(len(cfg["seeds"])):
            failed = [r["runs"][j] for r in cal if not r["runs"][j]["robust"]]
            for key in SCORES:
                ordered = sorted(score(run, key) for run in failed)
                for row in test:
                    run = row["runs"][j]
                    rank = 1 + len(ordered) - bisect_left(ordered, score(run, key))
                    run.setdefault("false_rank", {})[key] = rank


def summarize(rows, cfg, bounds):
    indices = _stratified_draws(rows, cfg["bootstrap_draws"])
    outcomes = np.array([[[s["center"], s["robust"]] for s in r["runs"]] for r in rows])

    def status(offer):
        return np.concatenate((offer[..., None], outcomes & offer[..., None]), axis=2).astype(int)

    cutoffs = np.array([[bounds[f"{r['n']}/{seed}/conditional"]["q"] for seed in cfg["seeds"]] for r in rows])
    original = status(np.array([[s["margin"] for s in r["runs"]] for r in rows]) >= cutoffs)
    result = {"original": _decision_summary(original, indices), "budgets": [], "quota": {}}
    ranks = {k: np.array([[s["false_rank"][k] for s in r["runs"]] for r in rows]) for k in SCORES}
    n = cfg["failures_per_size"]
    for alpha in BUDGETS:
        limit = int(alpha * (n + 1))
        decisions = {k: status(v <= limit) for k, v in ranks.items()}
        arms = {k: _decision_summary(v, indices) for k, v in decisions.items()}
        paired = {}
        for a, b in (("pass", "margin"), ("gain", "margin"), ("gain", "pass")):
            delta = (decisions[a] - decisions[b]).mean(1) * 100
            paired[f"{a}-{b}"] = {
                "verified_pp": _summary(delta[:, 2], indices),
                "false_pp": _summary(delta[:, 0] - delta[:, 2], indices),
            }
        result["budgets"].append({"alpha": alpha, "rank": limit, "arms": arms, "paired": paired})

    # Offline diagnostic only. Sort within size, never across strata or seeds.
    for key in SCORES:
        counts = np.zeros((len(cfg["seeds"]), n), int)
        for size in cfg["sizes"]:
            pool = [r for r in rows if r["n"] == size]
            for j in range(len(counts)):
                order = sorted(pool, key=lambda r: (*score(r["runs"][j], key), -r["parent"]), reverse=True)
                counts[j] += np.cumsum([r["runs"][j]["robust"] for r in order])
        result["quota"][key] = counts.tolist()
    return result


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("results.json", "report-kind.json")):
        raise FileExistsError(output)
    policy = export(source)
    cfg = json.loads((source / "protocol.json").read_text())
    lock = json.loads((source / "bounds.json").read_text())
    study = json.loads((source / "results.json").read_text())
    if study["calibration"] != lock or study["protocol"] != cfg:
        raise ValueError("Mismatched ranked evaluation")
    scores = json.loads((source / "calibration-scores.json").read_text())
    calibration = replay(source, cfg, policy, "calibration", scores)
    rows = replay(source, cfg, policy, "evaluation", study["rows"])
    false_ranks(calibration, rows, cfg)
    result = summarize(rows, cfg, lock["bounds"])
    reference = study["summary"]["arms"]["conditional"]
    np.testing.assert_array_equal(result["original"]["per_seed"], reference["decisions"]["per_seed"])
    quota = cfg["equal_quota_per_size"]
    np.testing.assert_array_equal(
        np.array(result["quota"]["margin"])[:, quota - 1], reference["quota_verified"]
    )
    record = {
        "source_sha256": {**policy["source_sha256"], "results.json": _digest(source / "results.json")},
        "code_sha256": hashes(("rank_budget", "rank_study", "response_ranks", "repair_calibration")),
        "protocol": cfg,
        "calibration": calibration,
        "rows": rows,
        "summary": result,
    }
    _write(output / "results.json", record)
    _write(output / "report-kind.json", {"kind": "rank-budget-v1"})
    for b in result["budgets"]:
        print(b["alpha"], {k: v["per_seed"] for k, v in b["arms"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/response-ranks"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/rank-budget"))
    args = parser.parse_args()
    run(args.source, args.output)
