"""A clock-pair route prior, a contextual route posterior, and local motion decoders."""

import numpy as np
import torch

from .shelf_routes import FEATURES

ARMS = ("coarse", "fine", "splice", "pooled", "routed")
LOCAL = ARMS[2:]


def columns(rows, field):
    return np.asarray([r[field] for r in rows])


def features(rows, model):
    z = (columns(rows, "x") - model["mean"]) / model["scale"]
    return np.column_stack((np.ones(len(rows)), np.clip(z, -5.0, 5.0)))


def prior(rows, model):
    a, b = columns(rows, "routes").T
    return np.asarray(model["clock_table"])[a, b]


def probabilities(rows, model):
    p = prior(rows, model)
    logits = np.log(p) + features(rows, model) @ model["route_weights"]
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return p, exp / exp.sum(axis=-1, keepdims=True)


def ridge(x, y, regularizer):
    # Penalizing the intercept also shrinks sparse route corrections toward zero.
    return np.linalg.solve(x.T @ x + regularizer * np.eye(x.shape[1]), x.T @ y)


def train(rows, cfg):
    x = columns(rows, "x")
    labels = np.array(
        [[r["reference"][str(h)]["route"] for h in cfg["reference_hz"]] for r in rows]
    )
    onehot = np.eye(3)[labels].mean(axis=1)
    counts = np.full((3, 3, 3), cfg["route_prior_count"])
    a, b = columns(rows, "routes").T
    np.add.at(counts, (a, b), onehot)
    model = {
        "features": list(FEATURES),
        "mean": x.mean(0).tolist(),
        "scale": x.std(0).clip(0.001).tolist(),
        "clock_table": (counts / counts.sum(-1, keepdims=True)).tolist(),
    }
    design = features(rows, model)
    z, offset, target = map(
        torch.as_tensor, (design, np.log(prior(rows, model)), onehot)
    )
    weights = torch.zeros((z.shape[1], 3), dtype=z.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights],
        max_iter=100,
        tolerance_grad=1e-10,
        tolerance_change=1e-13,
        line_search_fn="strong_wolfe",
    )

    def objective():
        optimizer.zero_grad()
        logp = torch.log_softmax(offset + z @ weights, dim=1)
        loss = (
            -(target * logp).sum(1).mean()
            + cfg["route_logit_penalty"] * weights.square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    model["route_weights"] = weights.detach().tolist()
    # Each parent has the same grid size. Each edit contributes half at either clock.
    residual = (
        np.array(
            [
                [r["reference"][str(h)]["motion"] for h in cfg["reference_hz"]]
                for r in rows
            ]
        )
        - columns(rows, "refined")[:, None, :]
    )
    active = columns(rows, "eligible")
    pooled = ridge(design[active], residual[active].mean(axis=1), cfg["ridge"])
    model["pooled"] = pooled.tolist()
    error = residual - (design @ pooled)[:, None, :]
    experts = []
    for route in range(3):
        i, ref = np.where(active[:, None] & (labels == route))
        # Partial pooling gives an unobserved route exactly the shared response.
        experts.append(
            ridge(design[i], error[i, ref], cfg["ridge"] * labels.shape[1]).tolist()
        )
    model["experts"] = experts
    return model


def decode(rows, model, cfg, route_override=None):
    """Map one predicted route to one outgoing state per edit; input needs no simulator fields."""
    p, q = probabilities(rows, model)
    route = q.argmax(1) if route_override is None else np.asarray(route_override)
    z = features(rows, model)
    base, refined = columns(rows, "base"), columns(rows, "refined")
    pooled = refined + z @ model["pooled"]
    routed = pooled + np.einsum("ij,ijk->ik", z, np.asarray(model["experts"])[route])
    motion = {}
    eligible = columns(rows, "eligible")[:, None]
    for name, target in zip(LOCAL, (refined, pooled, routed), strict=True):
        d = target - base
        factor = np.minimum(
            1, cfg["max_residual_m_s"] / np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        )
        motion[name] = base + np.where(eligible, d * factor[:, None], 0)
    return p, q, motion
