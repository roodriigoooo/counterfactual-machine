"""Check the portable policy against all seed-zero held-out decisions and reads."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .launch_policy import portable_policy, trial


def _verify(task):
    row, policy = task
    parent = row["parent"]
    out = trial(parent, row["n"], policy)
    expected = row["runs"]["0"]["launch_is"]
    j = expected["choices"]["selected"]
    actual = out["decision"]
    if out["probe"]["label"] != row["probe"] or j != actual["selection"]:
        raise ArithmeticError(f"Changed probe or selection on {parent}")
    result = {
        "parent": parent,
        "n": row["n"],
        "status": out["status"],
        "probe": row["probe"],
        "planning_ms": out["planning_ms"],
        "probe_calls": out["probe_calls"],
        "observed_calls": actual["observed_calls"],
        "forecast_calls": actual["forecast_calls"],
        "full_forecast_calls": actual["full_forecast_calls"],
        "selected": j,
        "original_m": out["original_m"],
        "forecast_original_m": actual["base_forecast_m"],
    }
    if j is None:
        if out["verifications"] or out["status"] != "abstained":
            raise ArithmeticError("An abstention must not trigger verification")
    else:
        label = row["labels"][j]
        if out["status"] != ("verified" if label["robust"] else "missed"):
            raise ArithmeticError(f"Verification changed on {parent}")
        np.testing.assert_allclose(
            [actual["lower_m"], out["worst_m"]],
            [expected["joint_lower_m"], label["worst_m"]],
            atol=1e-10,
            rtol=1e-10,
        )
        center = actual["commands"][j]["span"][0]
        result.update(
            forecast_gain_m=actual["mean_m"][center] - actual["base_forecast_m"],
            actual_gain_m=np.subtract(label["center_m"], row["initial_m"]).tolist(),
            lower_m=actual["lower_m"],
            worst_m=out["worst_m"],
            command=label["label"],
        )
    return result


def run(source, output, workers):
    file = source / "results.json"
    records = json.loads(file.read_text())["rows"]
    policy = json.loads(Path("configs/launch-policy.json").read_text())
    if policy != portable_policy(source):
        raise ValueError("Calibration export no longer matches its source")
    output.mkdir(exist_ok=True, parents=True)
    if (output / "results.json").exists():
        raise FileExistsError(output)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for i, r in enumerate(pool.map(_verify, ((row, policy) for row in records)), 1):
            rows.append(r)
            if i % 48 == 0:
                print(f"Matched {i}/{len(records)}", flush=True)
    result = {
        "workers": workers,
        "source_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "code_sha256": {
            k: hashlib.sha256(Path(__file__).with_name(k + ".py").read_bytes()).hexdigest()
            for k in ("launch_policy", "policy_audit", "lazy_repair", "predictive_weights")
        },
        "rows": rows,
    }
    (output / "results.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    (output / "report-kind.json").write_text('{"kind":"policy-audit-v1"}\n')
    print("Median / p95 planning ms", np.quantile([r["planning_ms"] for r in rows], [0.5, 0.95]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/factor-repairs"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/policy-audit"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.source, args.output, args.workers)
