"""Parent-level inference and measured examples for the finite shelf route experiment."""

import itertools

import numpy as np

from .relay_encounter import load, sha, write
from .relay_forecast import layout
from .relay_probability import estimate
from .relay_world import release
from .shelf_decoder import ARMS
from .shelf_routes import CONFIG, ROUTES, SPLITS


def cohort(root, cfg, split, folder):
    return [
        load(root / folder / f"{p}.json") for p in range(cfg[split][0], sum(cfg[split]))
    ]


def exposure(records, rates):
    counts = {}
    routes = np.array(
        [
            [[r["reference"][str(h)]["route"] for r in p["rows"]] for h in rates]
            for p in records
        ]
    )
    for h, matrix in zip(rates, routes.transpose(1, 0, 2), strict=True):
        counts[str(h)] = {
            k: {
                "edits": int((matrix == j).sum()),
                "parents": int((matrix == j).any(1).sum()),
            }
            for j, k in enumerate(ROUTES)
        }
        switches = matrix[:, 1:] != matrix[:, :-1]
        counts[str(h)].update(
            adjacent_switches=int(switches.sum()),
            switching_parents=int(switches.any(1).sum()),
        )
    disagreements = routes[:, 0] != routes[:, 1]
    stable = ~disagreements
    switch = stable[:, 1:] & stable[:, :-1] & (routes[:, 0, 1:] != routes[:, 0, :-1])
    return {
        "counts": counts,
        "disagree_edits": int(disagreements.sum()),
        "disagree_parents": int(disagreements.any(1).sum()),
        "stable_switch_pairs": int(switch.sum()),
        "stable_switch_parents": int(switch.any(1).sum()),
    }


def proper_scores(records, hz):
    labels = np.array([r["rates"][hz]["route"] for r in records])
    onehot = np.eye(3)[labels]
    out, per_parent = {}, {}
    for name in ("p_clock", "p_context"):
        p = np.array([r[name] for r in records])
        predicted = p.argmax(-1)
        brier = ((p - onehot) ** 2).sum(-1)
        logscore = -np.log((p * onehot).sum(-1))
        cm = np.zeros((3, 3), int)
        np.add.at(cm, (labels.ravel(), predicted.ravel()), 1)
        out[name] = {
            "brier": float(brier.mean()),
            "log_loss": float(logscore.mean()),
            "correct": int(np.trace(cm)),
            "confusion_true_by_predicted": cm.tolist(),
        }
        per_parent[name] = brier.mean(1)
    return out, per_parent["p_context"] - per_parent["p_clock"]


def path_metrics(records, hz):
    result = {}
    values = {}
    correct = np.array([r["rates"][hz]["true_transfer"] for r in records])
    routed_correct = (
        np.array([r["predicted_transfer"]["routed"] for r in records]) == correct
    )
    for name in ARMS:
        error = np.array([r["rates"][hz]["path"][name] for r in records])
        parent = error.mean(1)
        predicted = np.array([r["predicted_transfer"][name] for r in records])
        control_correct = predicted == correct
        result[name] = {
            "striker_mm": float(parent[:, 0].mean()),
            "receiver_mm": float(parent[:, 1].mean()),
            "parent_p90_mm": float(np.quantile(parent[:, 1], 0.9)),
            "worst_parent": records[parent[:, 1].argmax()]["parent"],
            "worst_parent_mm": float(parent[:, 1].max()),
            "invented": int((predicted & ~correct).sum()),
            "missed": int((correct & ~predicted).sum()),
            "repaired_by_routed": int((~control_correct & routed_correct).sum()),
            "introduced_by_routed": int((control_correct & ~routed_correct).sum()),
        }
        values[name] = parent[:, 1]
    return result, values


def motion_metrics(records, hz):
    active = np.array([r["eligible"] for r in records])
    route = np.array([r["rates"][hz]["route"] for r in records])
    res = {}
    for name in (*ARMS, "oracle"):
        per = [r["rates"][hz]["motion"][name] for r in records]
        speed = np.array([r["velocity_m_s"] for r in per])
        spin = np.array([r["rim_m_s"] for r in per])
        by_route = {}
        for k, mask in [
            ("eligible", active),
            *((s, active & (route == i)) for i, s in enumerate(ROUTES)),
        ]:
            by_route[k] = (
                {
                    "edits": int(mask.sum()),
                    "velocity_m_s": float(speed[mask].mean()),
                    "velocity_p95_m_s": float(np.quantile(speed[mask], 0.95)),
                    "rim_m_s": float(spin[mask].mean()),
                }
                if mask.any()
                else {"edits": 0}
            )
        res[name] = by_route
    return res


def grid_scores(records, method, rates):
    scores, scales, worst = [], [], []
    for r in records:
        out = r["predicted_travel_m"]
        scale = 0.001 + abs(np.subtract(out["coarse"], out["fine"]))
        y = np.array([r["rates"][str(h)]["true_travel_m"] for h in rates])
        error = abs(y - out[method]) / scale
        i, j = np.unravel_index(error.argmax(), error.shape)
        scores.append(float(error[i, j]))
        scales.append(scale)
        worst.append(
            {
                "parent": r["parent"],
                "peak": float(error[i, j]),
                "edit_m": r["edit_m"][j],
                "reference_hz": rates[i],
                "route": ROUTES[r["rates"][str(rates[i])]["route"][j]],
                "error_mm": float(1000 * error[i, j] * scale[j]),
            }
        )
    return np.array(scores), np.array(scales), worst


def calibration(calibrations, test, cfg):
    out = {}
    for name in ARMS:
        scores, scale, worst = grid_scores(test, name, cfg["reference_hz"])
        out[name] = {}
        for split, records in calibrations.items():
            train_scores = grid_scores(records, name, cfg["reference_hz"])[0]
            rank = int(np.ceil((len(records) + 1) * (1 - cfg["alpha"])))
            q = float(np.sort(train_scores)[rank - 1])
            out[name][split] = {
                "q": q,
                "rank": rank,
                "covered": int((scores <= q).sum()),
                "test_parents": len(test),
                "median_width_mm": float(2000 * q * np.median(scale)),
                "failures": [r for r in worst if r["peak"] > q],
            }
    return out


def representative(root, cfg, parents):
    # First test parent then first adjacent pair with stable face vs end at both rates.
    rates = cfg["reference_hz"]
    for parent in parents:
        rows = parent["rows"]
        for j, (u, v) in enumerate(itertools.pairwise(rows)):
            routes = [{r["reference"][str(h)]["route"] for h in rates} for r in (u, v)]
            if routes not in ([{0}, {1}], [{1}, {0}]):
                continue
            world = layout(parent["parent"], True)
            shelf = next(s for s in world.scene.segments if s.id == "shelf")
            xy = []
            endpoints = []
            for row in (u, v):
                h = rates[0]
                tick = row["reference"][str(h)]["first_tick"]
                full = release(world, row["edit_m"], h)[0][:, 0, :]
                xy.append(full[max(0, tick - h // 6) : tick + h // 8 : 8].tolist())
                endpoints.append(full[tick].tolist())
            return {
                "parent": parent["parent"],
                "indices": [j, j + 1],
                "edit_mm": [1000 * r["edit_m"] for r in (u, v)],
                "routes": [ROUTES[next(iter(s))] for s in routes],
                "xy": xy,
                "hit_xy": endpoints,
                "reference_hz": rates[0],
                "shelf": [shelf.a, shelf.b],
                "shelf_radius_m": shelf.radius,
                "striker_radius_m": world.scene.ball.radius,
            }
    return None


def summarize(root, cfg):
    tests = cohort(root, cfg, "test", "evaluated")
    test_inputs = cohort(root, cfg, "test", "parents")
    cals = {
        s: cohort(root, cfg, s, "evaluated")
        for s in SPLITS
        if s.startswith("calibration")
    }
    exposure_by_split = {
        s: exposure(cohort(root, cfg, s, "parents"), cfg["reference_hz"])
        for s in SPLITS
    }
    rates = {}
    gate = True
    for h in cfg["reference_hz"]:
        hz = str(h)
        proper, diff = proper_scores(tests, hz)
        metrics, values = path_metrics(tests, hz)
        comparisons = {
            k: estimate(values["routed"] - values[k], cfg["seed"], cfg["bootstrap"])
            for k in ARMS
            if k != "routed"
        }
        score = estimate(diff, cfg["seed"], cfg["bootstrap"])
        passed = (
            all(comparisons[k]["ci95"][1] < 0 for k in ("pooled", "splice", "fine"))
            and score["ci95"][1] < 0
        )
        gate &= passed
        rates[hz] = {
            "route_scores": proper,
            "contextual_minus_clock": score,
            "paths": metrics,
            "routed_minus_control_mm": comparisons,
            "motion": motion_metrics(tests, hz),
            "gate_passed": passed,
            "parent_receiver_mm": {k: v.tolist() for k, v in values.items()},
        }
    archive = load(root / "evaluated" / f"{cfg['archive'][0]}.json")
    source = load(root / "parents" / f"{cfg['archive'][0]}.json")["rows"][0]
    out = {
        "protocol": sha(CONFIG),
        "model_sha256": sha(root / "model.json"),
        "test_parents": [r["parent"] for r in tests],
        "routes": list(ROUTES),
        "exposure": exposure_by_split,
        "rates": rates,
        "calibration": calibration(cals, tests, cfg),
        "gate_passed": bool(gate),
        "gallery": representative(root, cfg, test_inputs),
        "archive": {"input": source, "forecasts": archive},
    }
    write(root / "results.json", out)
    write(root / "report-kind.json", {"kind": cfg["version"]})
    print(f"Fresh decision gate passed: {gate}", flush=True)
