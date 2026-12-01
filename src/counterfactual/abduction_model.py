"""Event-Graph GNN amortized posterior and matched Bayesian/MAP abduction engines."""

import math

import numpy as np
import torch
from torch import nn

from .abduction_world import MAX_NODES, prior_bounds, prior_midpoint
from .relay_adaptive import adaptive_forecast


def params_to_logit(theta, lo, hi, eps=1e-4):
    """Smooth bijection from bounded physical parameters [lo, hi] to R^3."""
    u = np.clip((theta - lo) / (hi - lo), eps, 1.0 - eps)
    return np.log(u / (1.0 - u))


def logit_to_params(eta, lo, hi):
    """Inverse bijection from R^3 to bounded physical parameters [lo, hi]."""
    s = 1.0 / (1.0 + np.exp(-np.clip(eta, -12.0, 12.0)))
    return lo + (hi - lo) * s


def logit_uniform_log_prior(eta):
    """Exact log-density of a Uniform([lo, hi]) prior transformed to logit space eta.

    Since theta = lo + (hi - lo) * sigmoid(eta), |d theta / d eta| = (hi - lo) * s * (1 - s),
    so log p(eta) = sum_d [log s_d + log(1 - s_d)] (exact up to constant).
    """
    e = np.clip(eta, -12.0, 12.0)
    return np.sum(-np.logaddexp(0.0, -e) - np.logaddexp(0.0, e), axis=-1)


def gaussian_cholesky_log_prob(eta, mu, tril):
    """Exact multivariate Gaussian log-density in R^3 given mean mu and lower-triangular Cholesky tril."""
    diff = eta - mu  # (..., 3)
    # Solve tril @ z = diff for 3x3 lower triangular tril
    z0 = diff[..., 0] / tril[0, 0]
    z1 = (diff[..., 1] - tril[1, 0] * z0) / tril[1, 1]
    z2 = (diff[..., 2] - tril[2, 0] * z0 - tril[2, 1] * z1) / tril[2, 2]
    quad = z0 * z0 + z1 * z1 + z2 * z2
    log_det = np.log(tril[0, 0]) + np.log(tril[1, 1]) + np.log(tril[2, 2])
    return -0.5 * (3.0 * math.log(2.0 * math.pi) + 2.0 * log_det + quad)


class EventGraphAbducer(nn.Module):
    """Temporal-residual + Event-Graph GNN predicting full-covariance posterior over (mass, e, mu)."""

    def __init__(self, seq_dim=16, node_dim=26, geom_dim=8, hidden=48):
        super().__init__()
        self.seq_net = nn.Sequential(
            nn.Conv1d(seq_dim, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.SiLU(),
        )
        self.node_in = nn.Sequential(
            nn.Linear(node_dim + hidden + geom_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mp1_self = nn.Linear(hidden, hidden)
        self.mp1_nbr = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.mp2_self = nn.Linear(hidden, hidden)
        self.mp2_nbr = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)

        self.attn = nn.Linear(hidden, 1)
        # 3 means + 3 diag Cholesky + 3 off-diag Cholesky = 9 outputs
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 9),
        )

    def forward(self, seq, geom, node_feats, node_spans, node_mask, adj):
        # seq: (B, 121, 16) -> conv -> (B, 121, H)
        h_seq = self.seq_net(seq.transpose(1, 2)).transpose(1, 2)
        bsz, n_nodes, _ = node_feats.shape
        hidden = h_seq.shape[-1]

        # Pool temporal residual features inside each event-window span [k0, k1]
        pooled = torch.zeros((bsz, n_nodes, hidden), dtype=seq.dtype, device=seq.device)
        t_idx = torch.arange(h_seq.shape[1], device=seq.device)[None, None, :]  # (1, 1, 121)
        k0 = node_spans[:, :, 0:1]  # (B, N, 1)
        k1 = node_spans[:, :, 1:2]  # (B, N, 1)
        in_span = ((t_idx >= k0) & (t_idx <= k1)).to(seq.dtype)  # (B, N, 121)
        denom = in_span.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pooled = torch.bmm(in_span, h_seq) / denom  # (B, N, H)

        geom_exp = geom[:, None, :].expand(-1, n_nodes, -1)
        h = self.node_in(torch.cat([node_feats, pooled, geom_exp], dim=-1))
        m = node_mask.to(seq.dtype)[..., None]
        h = h * m

        # Two rounds of residual event-graph message passing
        h = self.norm1(h + torch.nn.functional.silu(self.mp1_self(h) + torch.bmm(adj, self.mp1_nbr(h)))) * m
        h = self.norm2(h + torch.nn.functional.silu(self.mp2_self(h) + torch.bmm(adj, self.mp2_nbr(h)))) * m

        # Attentive readout + global node 0
        logits = self.attn(h).squeeze(-1).masked_fill(~node_mask, -1e9)
        weights = torch.softmax(logits, dim=-1)[..., None]
        g_att = (h * weights).sum(dim=1)
        g_cat = torch.cat([h[:, 0], g_att], dim=-1)
        out = self.head(g_cat)

        mu = out[:, :3].clamp(-5.0, 5.0)
        diag = torch.nn.functional.softplus(out[:, 3:6]) + 0.08
        off = out[:, 6:9].clamp(-2.5, 2.5)
        tril = torch.zeros((bsz, 3, 3), dtype=seq.dtype, device=seq.device)
        tril[:, 0, 0] = diag[:, 0]
        tril[:, 1, 1] = diag[:, 1]
        tril[:, 2, 2] = diag[:, 2]
        tril[:, 1, 0] = off[:, 0]
        tril[:, 2, 0] = off[:, 1]
        tril[:, 2, 1] = off[:, 2]
        return mu, tril


def nll_cholesky_loss(eta_true, mu, tril):
    """Exact multivariate Gaussian negative log-likelihood in unconstrained logit space."""
    diff = (eta_true - mu).unsqueeze(-1)  # (B, 3, 1)
    z = torch.linalg.solve_triangular(tril, diff, upper=False).squeeze(-1)  # (B, 3)
    log_det = torch.log(tril[:, 0, 0]) + torch.log(tril[:, 1, 1]) + torch.log(tril[:, 2, 2])
    nll = 0.5 * (3.0 * math.log(2.0 * math.pi) + 2.0 * log_det + (z * z).sum(dim=-1))
    return nll.mean()


def _collate(graphs):
    return (
        torch.as_tensor(np.stack([g["seq"] for g in graphs]), dtype=torch.float32),
        torch.as_tensor(np.stack([g["geom"] for g in graphs]), dtype=torch.float32),
        torch.as_tensor(np.stack([g["node_feats"] for g in graphs]), dtype=torch.float32),
        torch.as_tensor(np.stack([g["node_spans"] for g in graphs]), dtype=torch.long),
        torch.as_tensor(np.stack([g["node_mask"] for g in graphs]), dtype=torch.bool),
        torch.as_tensor(np.stack([g["adj"] for g in graphs]), dtype=torch.float32),
    )


def train_abducer(train_graphs, train_params, val_graphs, val_params, cfg, seed):
    """Train one EventGraphAbducer seed with exact NLL and validation checkpoint selection."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)

    y_tr = torch.as_tensor(params_to_logit(train_params, lo, hi), dtype=torch.float32)
    y_val = torch.as_tensor(params_to_logit(val_params, lo, hi), dtype=torch.float32)
    tr_tensors = _collate(train_graphs)
    val_tensors = _collate(val_graphs)

    model = EventGraphAbducer()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    best_val = float("inf")
    best_state = None
    n = len(train_graphs)
    bs = cfg["batch_size"]

    for _epoch in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            batch = [t[idx] for t in tr_tensors]
            opt.zero_grad()
            mu, tril = model(*batch)
            loss = nll_cholesky_loss(y_tr[idx], mu, tril)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_mu, v_tril = model(*val_tensors)
            v_loss = float(nll_cholesky_loss(y_val, v_mu, v_tril))
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def predict_posterior(model, graph):
    """Run one forward pass (<1 ms) and return (mu, tril) as numpy float64 arrays."""
    model.eval()
    with torch.no_grad():
        mu, tril = model(*_collate([graph]))
    return mu[0].numpy().astype(float), tril[0].numpy().astype(float)


def physics_log_likelihood(base_world, obs_xy, particles_theta, sigma_m):
    """Exact batched physics Gaussian log-likelihood of noisy u=0 positions across K particles."""
    k = len(particles_theta)
    edits = np.zeros(k, dtype=float)
    paths, _, _, _ = adaptive_forecast(
        base_world,
        edits,
        particles_theta[:, 0],
        1920,
        restitution_scale=particles_theta[:, 1],
        friction_scale=particles_theta[:, 2],
        record_events=False,
    )
    # Sum squared position error over both bodies and all 121 frames (60 Hz)
    sq_err = ((paths - obs_xy[None, ...]) ** 2).sum(axis=(1, 2, 3))
    return -0.5 * sq_err / (sigma_m * sigma_m)


def _normalize_log_weights(log_w):
    m = float(np.max(log_w))
    w = np.exp(log_w - m)
    w /= w.sum()
    ess = float(1.0 / np.sum(w * w))
    return w, ess


def infer_prior_is(base_world, obs_xy, cfg, seed):
    """Analytic control: blind importance sampling from uniform prior (budget = K physics evals)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    k = cfg["abduction_budget"]
    # Stratified Latin-hypercube draws across the 3D prior box
    u = np.empty((k, 3), dtype=float)
    for d in range(3):
        u[:, d] = (rng.permutation(k) + rng.uniform(size=k)) / k
    thetas = lo + (hi - lo) * u
    log_lik = physics_log_likelihood(base_world, obs_xy, thetas, cfg["likelihood_sigma_m"])
    weights, ess = _normalize_log_weights(log_lik)
    return thetas, weights, ess


def infer_map_opt(base_world, obs_xy, cfg, seed):
    """Analytic control: derivative-free coordinate/pattern MAP search (exact budget = K evals)."""
    lo, hi = prior_bounds(cfg)
    mid = prior_midpoint(cfg)
    budget = cfg["abduction_budget"]
    sigma = cfg["likelihood_sigma_m"]

    # Stage 1 (9 evals): midpoint + 8 corners (at 25%/75% box) to avoid bad local basins
    corners = []
    for a in (0.25, 0.75):
        for b in (0.25, 0.75):
            for c in (0.25, 0.75):
                corners.append(lo + (hi - lo) * np.array([a, b, c]))
    init = np.vstack([mid, corners])  # 9 evals
    ll = physics_log_likelihood(base_world, obs_xy, init, sigma)
    best_idx = int(np.argmax(ll))
    best_theta = init[best_idx].copy()
    best_ll = float(ll[best_idx])
    used = len(init)

    # Stage 2 (remaining 15 evals): shrinking coordinate pattern search around best
    step = 0.20 * (hi - lo)
    while used < budget:
        cands = []
        for d in range(3):
            for sgn in (-1.0, 1.0):
                cand = best_theta.copy()
                cand[d] = np.clip(cand[d] + sgn * step[d], lo[d], hi[d])
                cands.append(cand)
        cands = np.asarray(cands[: budget - used])
        c_ll = physics_log_likelihood(base_world, obs_xy, cands, sigma)
        used += len(cands)
        j = int(np.argmax(c_ll))
        if c_ll[j] > best_ll:
            best_ll = float(c_ll[j])
            best_theta = cands[j].copy()
        else:
            step *= 0.45

    return best_theta[None, :], np.array([1.0]), 1.0


def infer_gnn_amortized(model, graph, cfg, seed):
    """Pure amortized Event-Graph GNN posterior (0 extra physics evals at u=0!)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    mu, tril = predict_posterior(model, graph)
    m = cfg["rollout_particles"]
    # Include exact posterior mean + (m-1) Cholesky samples for low-variance Monte Carlo
    z = rng.normal(size=(m - 1, 3))
    etas = np.vstack([mu[None, :], mu[None, :] + z @ tril.T])
    thetas = logit_to_params(etas, lo, hi)
    weights = np.full(m, 1.0 / m, dtype=float)
    return thetas, weights, float(m), (mu, tril)


def infer_gnn_snis(model, graph, base_world, obs_xy, cfg, seed):
    """Hybrid Event-Graph GNN defensive proposal + exact physics SNIS reweighting (budget = K evals)."""
    rng = np.random.default_rng(seed)
    lo, hi = prior_bounds(cfg)
    mu, tril = predict_posterior(model, graph)
    k = cfg["abduction_budget"]
    w_prior = cfg["defensive_prior_weight"]
    n_prior = max(2, int(round(k * w_prior)))
    n_gnn = k - n_prior

    # Sample n_gnn from q_phi (including exact mean) and n_prior from uniform prior
    z = rng.normal(size=(n_gnn - 1, 3))
    etas_gnn = np.vstack([mu[None, :], mu[None, :] + z @ tril.T])
    thetas_prior = rng.uniform(lo, hi, size=(n_prior, 3))
    etas_prior = params_to_logit(thetas_prior, lo, hi)
    etas = np.vstack([etas_gnn, etas_prior])
    thetas = logit_to_params(etas, lo, hi)

    # Exact log-density under defensive proposal q_def(eta) = (1 - w_p) q_gnn(eta) + w_p p_prior(eta)
    log_q_gnn = gaussian_cholesky_log_prob(etas, mu, tril)
    log_p_prior = logit_uniform_log_prior(etas)
    log_q_def = np.logaddexp(
        math.log(1.0 - w_prior) + log_q_gnn,
        math.log(w_prior) + log_p_prior,
    )
    log_lik = physics_log_likelihood(base_world, obs_xy, thetas, cfg["likelihood_sigma_m"])
    log_w = log_lik + log_p_prior - log_q_def
    weights, ess = _normalize_log_weights(log_w)
    return thetas, weights, ess, (mu, tril)


def compress_particles(thetas, weights, m):
    """Deterministically retain the top-m highest-weight particles (renormalized) for fast rollout."""
    if len(thetas) <= m:
        return thetas, weights / weights.sum()
    idx = np.argsort(weights)[-m:]
    w = weights[idx]
    return thetas[idx], w / w.sum()


def rollout_posterior_edits(base_world, grid, thetas, weights):
    """Batch-rollout M posterior particles x E edits through adaptive_1920 in ONE call."""
    m, e = len(thetas), len(grid)
    edits_flat = np.tile(grid, m)
    masses_flat = np.repeat(thetas[:, 0], e)
    e_flat = np.repeat(thetas[:, 1], e)
    mu_flat = np.repeat(thetas[:, 2], e)
    paths, pairs, travels, _ = adaptive_forecast(
        base_world,
        edits_flat,
        masses_flat,
        1920,
        restitution_scale=e_flat,
        friction_scale=mu_flat,
        record_events=False,
    )
    paths = paths.reshape(m, e, *paths.shape[1:])       # (M, E, 121, 2, 2)
    pairs = (pairs >= 0).reshape(m, e)                   # (M, E)
    travels = travels.reshape(m, e)                      # (M, E)
    w = weights[:, None]                                 # (M, 1)
    mean_path = (paths * w[:, :, None, None, None]).sum(axis=0)
    mean_travel = (travels * w).sum(axis=0)
    var_travel = (((travels - mean_travel[None, :]) ** 2) * w).sum(axis=0)
    sd_travel = np.sqrt(np.maximum(var_travel, 0.0))
    prob_transfer = (pairs * w).sum(axis=0)
    return {
        "paths": paths,
        "travels": travels,
        "mean_path": mean_path,
        "mean_travel": mean_travel,
        "sd_travel": sd_travel,
        "prob_transfer": prob_transfer,
    }
