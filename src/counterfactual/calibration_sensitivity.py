"""How sensitive is a frozen command to the sample used to calibrate its bound?"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .factor_repairs import _write
from .response_bank import _digest


def acceptance_table(n, rank):
    """Exact nonparametric bootstrap probability at each possible empirical count.

    A resampled rank-r cutoff clears a fixed z if at least r of n sampled
    scores lie at or below z. This also handles ties. The separate constraint
    z >= 0 accounts for clipping the original cutoff at zero.
    """
    if not 1 <= rank <= n:
        raise ValueError("Rank must be between one and the calibration sample size")
    p = np.arange(n + 1, dtype=float) / n
    result = np.zeros_like(p)
    for k in range(rank, n + 1):
        result += float(math.comb(n, k)) * p**k * (1 - p) ** (n - k)
    return result.clip(0, 1)


def acceptance(scores, z, rank):
    scores = np.asarray(scores, dtype=float)
    z = np.asarray(z, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or not np.isfinite(z).all():
        raise ValueError("Require finite calibration and evaluation scores")
    counts = np.searchsorted(np.sort(scores), z, side="right")
    return np.where(z >= 0, acceptance_table(len(scores), rank)[counts], 0)


def _arrays(rows, arms, seeds, goal):
    values = np.empty((len(rows), len(arms), len(seeds), 3))
    for i, r in enumerate(rows):
        for j, arm in enumerate(arms):
            for l, seed in enumerate(seeds):
                a = r["runs"][str(seed)]["arms"][arm]
                values[i, j, l] = a["calibration_score"], a["z"], r["worst_m"][a["winner"]] >= goal
    return values


def sensitivity(calibration, test, arms, cfg, bounds, draws, seed=704753):
    """Paired bootstrap within size on both splits, independently of each other.

    The same parent indices apply to all seeds and arms. The winner, its
    score and verification label do not depend on the calibration cutoff.
    """
    if len(arms) != 2 or len(set(arms)) != 2 or draws < 1:
        raise ValueError("Need two distinct policies and positive bootstrap count")
    if len({r["parent"] for r in calibration + test}) != len(calibration) + len(test):
        raise ValueError("The two sets must contain unique and disjoint parents")
    seeds, goal = cfg["seeds"], cfg["goal_m"]
    rng = np.random.default_rng(seed)
    boot = np.zeros((draws, 2, 2))
    expected = np.zeros((2, 2))
    observed = np.zeros_like(expected)
    details = []
    for n in cfg["sizes"]:
        cal = [r for r in calibration if r["n"] == n]
        evaluation = [r for r in test if r["n"] == n]
        c = _arrays(cal, arms, seeds, goal)[..., 0]
        _, z, success = np.moveaxis(_arrays(evaluation, arms, seeds, goal), -1, 0)
        rank = math.ceil((len(cal) + 1) * (1 - cfg["alpha"]))
        cutoff = np.maximum(0, np.sort(c, axis=0)[rank - 1])
        prob = np.zeros_like(z)
        for j, method in enumerate(arms):
            for k, s in enumerate(seeds):
                stored = bounds[f"{n}/{s}/{method}"]
                if (stored["rank"], stored["q"]) != (rank, cutoff[j, k]):
                    raise ValueError("Calibration does not match the frozen policy")
                prob[:, j, k] = acceptance(c[:, j, k], z[:, j, k], rank)
        status = (z >= cutoff).astype(float)
        for array, weight in ((observed, status), (expected, prob)):
            array[:, 0] += weight.sum(0).mean(1)
            array[:, 1] += (weight * success).sum(0).mean(1)
        details.append(
            {
                "n": n,
                "calibration": len(cal),
                "evaluation": len(evaluation),
                "rank": rank,
                "parents": [r["parent"] for r in evaluation],
                "empirical_count": np.stack([(c <= value).sum(0) for value in z]).tolist(),
                "score": z.tolist(),
                "success": success.astype(int).tolist(),
                "probability": prob.tolist(),
                "cutoff": cutoff.tolist(),
            }
        )
        # Keep memory independent of the number of resamples.
        for start in range(0, draws, 256):
            size = min(256, draws - start)
            cal_id = rng.integers(len(cal), size=(size, len(cal)))
            test_id = rng.integers(len(evaluation), size=(size, len(evaluation)))
            threshold = np.maximum(0, np.partition(c[cal_id], rank - 1, axis=1)[:, rank - 1])
            offer = z[test_id] >= threshold[:, None]
            sub = boot[start : start + size]
            sub[:, :, 0] += offer.sum(1).mean(2)
            sub[:, :, 1] += (offer * success[test_id]).sum(1).mean(2)
    joint_difference = (boot[:, 0] - boot[:, 1]) * (100 / len(test))
    return {
        "arms": arms,
        "seeds": seeds,
        "draws": draws,
        "seed": seed,
        "parents": len(test),
        "observed": observed.tolist(),
        "expected_calibration_only": expected.tolist(),
        "difference_pp": ((observed[0] - observed[1]) * 100 / len(test)).tolist(),
        "joint_ci95_pp": np.quantile(joint_difference, [0.025, 0.975], axis=0).T.tolist(),
        "strata": details,
    }


def run(source, output, a, b, draws):
    saved = source / "results.json"
    report = json.loads(saved.read_text())
    path = source / "calibration-scores.json"
    lock = report["calibration"]
    if _digest(path) != lock["scores_sha256"]:
        raise ValueError("Calibration scores changed since evaluation")
    calibration = json.loads(path.read_text())
    result = sensitivity(calibration, report["rows"], [a, b], report["protocol"], lock["bounds"], draws)
    for j, name in enumerate((a, b)):
        counts = report["summary"]["arms"][name]["decisions"]
        np.testing.assert_allclose(
            result["observed"][j], [counts["proposed"], counts["robust"]], atol=1e-11, rtol=0
        )
    comparison = report["summary"]["paired"][a + "-" + b]
    result.update(
        fixed_ci95_pp=[comparison[k]["ci95"] for k in ("proposal_rate_pp", "robust_yield_pp")],
        results_sha256=_digest(saved),
        scores_sha256=_digest(path),
        study=report["protocol"]["protocol"],
        metric_order=["proposed", "robust"],
    )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists():
        raise FileExistsError(output)
    _write(output / "results.json", result)
    _write(output / "report-kind.json", {"kind": "calibration-sensitivity-v1"})
    print({k: v for k, v in result.items() if k != "strata"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs=2, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    run(args.source, args.output, *args.arms, args.draws)
