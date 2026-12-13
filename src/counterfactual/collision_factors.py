"""Local, scale-invariant evidence for mass ratios in a disk contact graph.

A small shared head maps noisy position windows to a distribution over log
mass ratios. A second network is an optional training-only discriminator.
At prediction time, sum-product on a forest turns ratios into joint samples
under the original bounded mass prior, with a known proposal density.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N_BINS = 31
WINDOWS = (2, 3, 5)
FEATURES = 2 + len(WINDOWS) * 8


def ratio_grid(bounds, bins=N_BINS):
    """Exact bin masses for R = log(B/A), A,B iid uniform on [low, high]."""
    low, high = bounds
    if not 0 < low < high:
        raise ValueError("Mass bounds must be positive and increasing")
    support = np.log(high / low)
    edges = np.linspace(-support, support, bins + 1)
    z = np.exp(np.abs(edges))
    tail = (high - low * z) ** 2 / (2 * z * (high - low) ** 2)
    cdf = np.where(edges < 0, tail, 1 - tail)
    return edges, np.diff(cdf)


def _local_features(xy, i, j, k, normal, gap):
    """Two orientations of the same encounter, invariant to a horizontal reflection."""
    ab = np.array([i, j])
    facing = np.stack((normal, -normal))
    columns = [facing[:, 1], np.full(2, gap / 0.02)]
    for width in WINDOWS:
        before = (xy[k, ab] - xy[k - width, ab]) * (60 / width)
        after = (xy[k + width, ab] - xy[k, ab]) * (60 / width)
        delta = after - before
        impulse = np.sum(delta * facing, axis=1)
        horizontal = abs(delta[:, 0])
        magnitude = np.linalg.norm(delta, axis=1)
        # For an isolated impact, the opposite jumps have ratio m_j / m_i.
        # Short windows trade noise for less contamination by later impulses.
        columns.extend(
            [
                np.sum(before * facing, axis=1),
                np.sum(after * facing, axis=1),
                before[:, 1],
                after[:, 1],
                np.log((horizontal + 0.12) / (horizontal[::-1] + 0.12)),
                np.log((magnitude + 0.12) / (magnitude[::-1] + 0.12)),
                (impulse - impulse[::-1]) / (0.2 + np.abs(impulse).sum()),
                np.full(2, np.linalg.norm(delta.sum(0)) / (0.2 + magnitude.sum())),
            ]
        )
    return np.column_stack(columns).astype(np.float32)


def contact_windows(world, observations, sigma):
    """One salient candidate per pair per drop, using neither contact labels nor mass."""
    n = world.n_bodies
    i, j = np.triu_indices(n, 1)
    radii = np.array([b.radius for b in world.bodies])
    initial = np.array([b.position for b in world.bodies])
    out = {}
    pad = max(WINDOWS)
    for drop, (_, xy) in enumerate(observations):
        if len(xy) <= 2 * pad:
            continue
        relative = xy[:, i] - xy[:, j]
        distance = np.linalg.norm(relative, axis=2)
        gap = distance - (radii[i] + radii[j])
        normal = relative / np.maximum(distance[..., None], 1e-12)
        kink = (relative[6:] - 2 * relative[3:-3] + relative[:-6]) * 20
        turn = np.zeros_like(distance)
        turn[3:-3] = (kink * normal[3:-3]).sum(-1)
        moved = np.max(np.linalg.norm(xy - initial, axis=-1), axis=0) > 5 * sigma
        admissible = (gap < 0.022 + 3 * sigma) & (moved[i] & moved[j])
        admissible[:pad] = admissible[-pad:] = False
        score = np.where(admissible, turn - np.maximum(gap, 0) * 12, -np.inf)
        for p in np.flatnonzero(score.max(0) > max(0.45, 2.5 * np.sqrt(12) * sigma * 20)):
            k = int(np.argmax(score[:, p]))
            pair = int(i[p]), int(j[p])
            if pair not in out:
                out[pair] = np.zeros((len(observations), 2, FEATURES), dtype=np.float32)
            out[pair][drop] = _local_features(xy, *pair, k, normal[k, p], gap[k, p])
    return out


def momentum_potentials(windows, bounds, sigma):
    """Parameter-free contrast using horizontal momentum across a three-frame window.

    With iid position noise, each velocity jump has variance 6 sigma² / dt².
    Project the two signed jumps orthogonally to (m_j/m_i, 1) to remove the
    unknown impulse. Other contacts and support friction can violate isolation.
    """
    edges, prior = ratio_grid(bounds)
    ratio = np.exp((edges[:-1] + edges[1:]) / 2)
    noise = np.sqrt(6) * sigma * 20
    factors = {}
    for pair, x in windows.items():
        ny = x[:, :, 0]
        nx = np.sqrt(np.maximum(0, 1 - ny**2))
        # Recover the signed horizontal projection from the local representation.
        # Reversing the pair reverses both the normal and the impulse.
        start = 2 + WINDOWS.index(3) * 8
        before, after, vy0, vy1 = np.moveaxis(x[:, :, start : start + 4], -1, 0)
        jump = ((after - before) - ny * (vy1 - vy0)) / np.maximum(nx, 1e-5)
        valid = (nx[:, 0] > 1e-4) & x.any(axis=(1, 2))
        a, b = jump[valid].T
        residual = (a[:, None] - b[:, None] * ratio) / np.sqrt(1 + ratio**2)
        score = -0.5 * ((residual / noise) ** 2).sum(0)
        mass = prior * np.exp(np.maximum(score - score.max(), -80))
        factors[pair] = mass / mass.sum()
    return factors


class EdgeEncoder(nn.Module):
    """Pool only releases with evidence for this edge, preserving both orientations."""

    def __init__(self, outputs, hidden):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(FEATURES, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.readout = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, outputs))

    def forward(self, x):
        valid = x.ne(0).any(dim=(-2, -1), keepdim=True)
        local = self.local(x)
        mean = (valid * local).sum(1) / valid.sum(1).clamp_min(1)
        peak = local.masked_fill(~valid, -torch.inf).amax(1)
        return self.readout(torch.cat((mean, peak), dim=-1))


class RatioHead(nn.Module):
    """A quadratic tilt of the known prior with a learned no-information component."""

    def __init__(self, bounds, hidden=24):
        super().__init__()
        edges, prior = ratio_grid(bounds)
        self.register_buffer("centers", torch.tensor((edges[:-1] + edges[1:]) / 2, dtype=torch.float32))
        self.register_buffer("base", torch.tensor(prior, dtype=torch.float32))
        self.encoder = EdgeEncoder(3, hidden)

    def forward(self, x):
        raw = self.encoder(x)
        # Exchanging the endpoints must negate log(m_j / m_i) exactly.
        location = self.centers[-1] * torch.tanh((raw[:, 0, :1] - raw[:, 1, :1]) / 2)
        scale, trust = raw[:, :, 1:].mean(1).split(1, dim=1)
        z = (self.centers - location) / (0.06 + F.softplus(scale))
        tilted = torch.softmax(self.base.log() - 0.5 * z.square(), dim=1)
        return torch.lerp(self.base, tilted, 0.995 * torch.sigmoid(trust))


class RatioCritic(nn.Module):
    """Discriminate genuine (observation, ratio) pairs from conditional draws."""

    def __init__(self, hidden=24):
        super().__init__()
        self.encoder = EdgeEncoder(N_BINS, hidden)

    def forward(self, x):
        score = self.encoder(x)
        return 0.5 * (score[:, 0] + score[:, 1].flip(1))


def fit_ratio_head(train, val, cfg, seed, adversarial):
    """Integrate both players' expectations over all bins without discrete gradients."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = RatioHead(cfg["mass_bounds"], cfg["hidden"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"])
    if adversarial:
        critic = RatioCritic(cfg["hidden"])
        adversary = torch.optim.AdamW(critic.parameters(), lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    best = float("inf")
    history = []
    train_x, train_y = train
    val_x, val_y = val
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(train_x))
        for start in range(0, len(order), cfg["batch_size"]):
            index = order[start : start + cfg["batch_size"]]
            x, label = train_x[index], train_y[index]
            probability = head(x)
            loss = F.nll_loss(probability.log(), label)
            if adversarial:
                score = critic(x)
                positive = F.softplus(-score.gather(1, label[:, None])).mean()
                negative = (probability.detach() * F.softplus(score)).sum(1).mean()
                adversary.zero_grad(set_to_none=True)
                (positive + negative).backward()
                adversary.step()
                # Non-saturating generator objective. The proper log score remains
                # active even if the critic cannot distinguish the two samples.
                loss = (
                    loss
                    + cfg["adversarial_weight"] * (probability * F.softplus(-score.detach())).sum(1).mean()
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            nll = float(F.nll_loss(head(val_x).log(), val_y))
        history.append(nll)
        if nll < best:
            best = nll
            best_epoch = epoch + 1
            state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return head.eval(), {"val_nll": best, "epoch": best_epoch, "history": history}


@torch.inference_mode()
def edge_potentials(head, windows):
    if not windows:
        return {}
    x = torch.from_numpy(np.stack(list(windows.values())))
    probabilities = head(x).double().numpy()
    return dict(zip(windows, probabilities, strict=True))


@dataclass(frozen=True)
class ConditionalMass:
    disk: int
    parent: int | None
    probabilities: np.ndarray


def mass_forest(n, probabilities, bounds, cells=64):
    """Sum-product on the most informative acyclic set of observed pair factors.

    Cells have equal physical width and uniform density inside each cell. Factor
    values use cell centers. The resulting piecewise-constant proposal is fully
    normalized, including the common mass scale and each disconnected component.
    """
    edges, prior = ratio_grid(bounds)
    centers = bounds[0] + (bounds[1] - bounds[0]) * (np.arange(cells) + 0.5) / cells
    ratios = np.log(centers[None, :] / centers[:, None])
    index = np.searchsorted(edges[1:-1], ratios)
    components = list(range(n))
    graph = [[] for _ in range(n)]

    def information(pair):
        q = probabilities[pair]
        return float(q @ np.log(q / prior))

    for i, j in sorted(probabilities, key=lambda pair: (-information(pair), pair)):
        if components[i] == components[j]:
            continue
        component = components[j]
        components = [components[i] if c == component else c for c in components]
        factor = (probabilities[i, j] / prior)[index]
        graph[i].append((j, factor))
        graph[j].append((i, factor.T))

    def visit(i, parent, link):
        # The child returns its subtree through a single length-cells message.
        children = []
        belief = np.ones(cells)
        for j, matrix in graph[i]:
            if j != parent:
                message, subtree = visit(j, i, matrix)
                belief *= message
                children.extend(subtree)
        joint = belief[None, :] if parent is None else link * belief[None, :]
        mass = joint.sum(1, keepdims=True)
        node = ConditionalMass(i, parent, joint / mass)
        return mass[:, 0] / cells, [node, *children]

    roots = sorted({min(i for i, value in enumerate(components) if value == c) for c in components})
    return [node for root in roots for node in visit(root, None, None)[1]]


def draw_masses(forest, uniforms, bounds, prior_draws=0):
    """Inverse Rosenblatt draws and log(prior / proposal) for a defensive mixture."""
    count, n = uniforms.shape
    if not 0 <= prior_draws <= count or len(forest) != n:
        raise ValueError("Incompatible mass forest or defensive sample count")
    fraction = prior_draws / count
    samples = np.empty_like(uniforms, dtype=float)
    bins = np.zeros_like(uniforms, dtype=int)
    log_ratio = np.zeros(count)
    for node in forest:
        i = node.disk
        probs = node.probabilities
        cells = probs.shape[1]
        if node.parent is None:
            probs = np.broadcast_to(probs, (count, cells))
        else:
            probs = probs[bins[:, node.parent]]
        cdf = probs.cumsum(1)
        u = uniforms[:, i]
        chosen = np.minimum((u[:, None] >= cdf).sum(1), cells - 1)
        chosen[:prior_draws] = np.floor(cells * u[:prior_draws]).astype(int)
        bins[:, i] = chosen
        p = probs[np.arange(count), chosen]
        offset = (u - cdf[np.arange(count), chosen] + p) / p
        samples[:, i] = (chosen + np.clip(offset, 0, 1)) / cells
        samples[:prior_draws, i] = u[:prior_draws]
        log_ratio += np.log(cells * p)
    log_q_over_prior = np.logaddexp(
        np.log(fraction) if fraction else -np.inf,
        (np.log1p(-fraction) if fraction < 1 else -np.inf) + log_ratio,
    )
    return bounds[0] + samples * (bounds[1] - bounds[0]), -log_q_over_prior
