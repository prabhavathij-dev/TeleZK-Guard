"""Server-side aggregation rules: baselines and Q-MKCM (Sec. 3.4).

Every aggregator takes U (n x d float32, already de-quantised where relevant)
plus a context dict and returns (aggregate_update [d], info dict).
"""
import math

import torch


# --------------------------------------------------------------------------- helpers
def pairwise_sqdist(U):
    g = U @ U.T
    n = g.diag()
    return (n[:, None] + n[None, :] - 2 * g).clamp_min(0)


def cosine_dist_matrix(U):
    Un = U / (U.norm(dim=1, keepdim=True) + 1e-12)
    return 1 - Un @ Un.T


def krum_scores(D, f):
    n = D.shape[0]
    m = max(n - f - 2, 1)
    return torch.sort(D, dim=1).values[:, 1:m + 1].sum(1)


def ecdf(v):
    """Empirical CDF value of each element within v (ties -> max rank)."""
    return (v[None, :] <= v[:, None]).float().mean(1)


def copod_scores(X):
    """COPOD (Li et al., ICDM'20) outlier scores for rows of X (n x p)."""
    n = X.shape[0]
    ul = (X[None, :, :] <= X[:, None, :]).float().mean(1).clamp_min(1.0 / (n + 1))
    ur = (X[None, :, :] >= X[:, None, :]).float().mean(1).clamp_min(1.0 / (n + 1))
    xc = X - X.mean(0)
    skew = (xc ** 3).mean(0) / (xc.pow(2).mean(0).pow(1.5) + 1e-12)
    us = torch.where(skew[None, :] < 0, ul, ur)
    ol, or_, os_ = -ul.log().sum(1), -ur.log().sum(1), -us.log().sum(1)
    return torch.maximum(torch.maximum(ol, or_), os_)


# --------------------------------------------------------------------------- baselines
def agg_fedavg(U, ctx):
    w = ctx.get("weights")
    if w is None:
        return U.mean(0), {}
    w = w / w.sum()
    return (w[:, None] * U).sum(0), {}


def agg_median(U, ctx):
    return U.median(0).values, {}


def agg_trimmed_mean(U, ctx):
    n, f = U.shape[0], ctx["f"]
    b = min(f, (n - 1) // 2)
    s = torch.sort(U, dim=0).values
    return s[b:n - b].mean(0), {}


def agg_multikrum(U, ctx):
    n, f = U.shape[0], ctx["f"]
    sc = krum_scores(pairwise_sqdist(U), f)
    m = max(n - f, 1)
    sel = torch.argsort(sc)[:m]
    return U[sel].mean(0), {"selected": sel.tolist()}


def agg_dos(U, ctx):
    """Distance-based Outlier Suppression (Alkhunaizi et al., MICCAI'22)."""
    De = pairwise_sqdist(U).sqrt()
    Dc = cosine_dist_matrix(U)
    score = copod_scores(De) + copod_scores(Dc)
    # Standardise before the softmax: raw COPOD sums span tens of nats, which collapses the
    # softmax onto a single client (effective n ~ 1.3) and would cripple the baseline.
    z = (score - score.mean()) / (score.std() + 1e-12)
    w = torch.softmax(-z, 0)
    return (w[:, None] * U).sum(0), {"weights": w.tolist()}


def agg_fltrust(U, ctx):
    g0 = ctx["root_update"]
    cos = (U @ g0) / (U.norm(dim=1) * g0.norm() + 1e-12)
    ts = torch.relu(cos)
    if ts.sum() == 0:
        return torch.zeros_like(g0), {"trust": ts.tolist()}
    Un = U * (g0.norm() / (U.norm(dim=1, keepdim=True) + 1e-12))
    return (ts[:, None] * Un).sum(0) / ts.sum(), {"trust": ts.tolist()}


def agg_fedshield(U, ctx):
    """FedShield-style mean-median aggregation (Alajaji et al., 2026):
    Krum-scored narrow top-2 mean combined with a coordinate-wise median."""
    sc = krum_scores(pairwise_sqdist(U), ctx["f"])
    top2 = torch.argsort(sc)[:2]
    return 0.5 * (U[top2].mean(0) + U.median(0).values), {"top2": top2.tolist()}


# --------------------------------------------------------------------------- Q-MKCM
class JLSketcher:
    """Round-specific Rademacher projection Phi in {-1,+1}^{d_sk x d} (scaled 1/sqrt(d_sk)),
    generated chunk-wise from a public seed so it never has to be stored."""

    def __init__(self, d, d_sk=64, chunk=1 << 21):
        self.d, self.d_sk, self.chunk = d, d_sk, chunk

    @torch.no_grad()
    def __call__(self, U, seed):
        g = torch.Generator(device=U.device).manual_seed(int(seed))
        S = torch.zeros(U.shape[0], self.d_sk, device=U.device)
        for a in range(0, self.d, self.chunk):
            b = min(a + self.chunk, self.d)
            phi = torch.randint(0, 2, (self.d_sk, b - a), generator=g, device=U.device, dtype=torch.int8)
            phi = phi.to(U.dtype).mul_(2).sub_(1)
            S += U[:, a:b] @ phi.T
        return S / math.sqrt(self.d_sk)


def agg_qmkcm(U, ctx):
    """Q-MKCM: (0) norm-bound gate (stand-in for the in-circuit L2/Linf check),
    (1) COPOD-style tail scoring of Krum-Euclidean + cosine-to-median scores on
    JL sketches, keep M = n_val - f, softmax trust weights, (2) bucketed weighted
    means and coordinate-wise median across buckets."""
    o = ctx.get("qmkcm", {})
    use_norm, use_euc, use_cos, use_bucket = (o.get("norm", True), o.get("euc", True), o.get("cos", True),
                                              o.get("bucket", True))
    d_sk, B, gamma = o.get("d_sk", 64), o.get("buckets", 3), o.get("gamma", 2.0)
    noise_mult = o.get("sk_noise", 0.05)
    n, f = U.shape[0], ctx["f"]
    dev = U.device
    info = {}

    # ---- (0) norm bounds tau_2 / tau_inf (public; derived from the previous round)
    valid = torch.ones(n, dtype=torch.bool, device=dev)
    l2 = ctx["l2_pre"] if ctx.get("l2_pre") is not None else U.norm(dim=1)
    masked = o.get("masked", False)
    if use_norm:
        st = ctx["state"]
        tau2 = st.get("tau2")
        linf_layers = ctx["layer_linf"]                       # (n, L) per-layer max |delta| (public INT8 scales*127)
        tauinf = st.get("tauinf")
        strict = o.get("gate", "capped") == "strict"
        # Per-layer L-inf reference: the plain median (strict, original) or the quantile (K+f)/(2K),
        # which is the honest median even when all f Byzantine clients sit below it (flat, small
        # sign-vector updates would otherwise drag the bound down onto honest clients).
        q_inf = 0.5 if strict else min((n + f) / (2.0 * n), 0.9)
        if tau2 is None:                                      # round 0: robust in-round calibration
            tau2 = o.get("tau_mult", 2.0) * l2.median()
            tauinf = o.get("tauinf_mult", 2.0) * linf_layers.quantile(q_inf, dim=0)
        if ctx.get("layer_sat") is not None:                  # masked protocol: saturation indicators (Eq. 3)
            exceed = ctx["layer_sat"].float().mean(1)
        else:
            exceed = (linf_layers > tauinf[None, :]).float().mean(1)    # fraction of layers over the bound
        if strict:
            # original gate (kept as the guard_v1 ablation): every layer must pass. Fails under
            # attacks with deliberately flat/small updates, which drag the median-based bound down
            # and get honest clients with one spiky layer rejected.
            valid &= l2 <= tau2
            valid &= exceed == 0
        else:
            # capped gate: reject only clearly oversized updates (L2 over tau_2, or most layers over
            # tau_inf), and never more than f clients -- at most f are Byzantine, so rejecting more
            # would necessarily remove honest clients.
            viol = torch.maximum(l2 / tau2, 2 * exceed)               # >1 means over a bound
            bad = viol > 1
            if bad.sum() > f:
                keep_bad = torch.argsort(viol, descending=True)[:f]
                bad = torch.zeros_like(bad); bad[keep_bad] = True
            valid &= ~bad
        if valid.sum() < max(3, n // 4):                       # never reject (almost) everyone
            valid = torch.ones(n, dtype=torch.bool, device=dev)
        info["norm_rejected"] = (~valid).nonzero().flatten().tolist()
        st["tau2"] = o.get("tau_mult", 2.0) * l2[valid].median()
        st["tauinf"] = o.get("tauinf_mult", 2.0) * (linf_layers[valid].median(0).values if strict
                                                     else linf_layers[valid].quantile(q_inf, dim=0))
    idx = valid.nonzero().flatten()
    V = U[idx]
    nv = V.shape[0]
    # Clients rejected by the norm gate count against the public Byzantine budget f:
    # the paper accepts M = K - f clients in total (not |K_val| - f).
    f_eff = min(max(f - (n - nv), 0), max(nv - 3, 0))

    # ---- (1) JL sketches + scores
    sk = JLSketcher(U.shape[1], d_sk)(V, seed=ctx["round_seed"])
    if noise_mult > 0:
        sk = sk + noise_mult * (sk.norm(dim=1).median() / math.sqrt(d_sk)) * torch.randn_like(sk)
    O = torch.zeros(nv, device=dev)
    if use_euc:
        De = krum_scores(pairwise_sqdist(sk), f_eff)
        O += -torch.log(1 - ecdf(De) + 1.0 / (nv + 1))
    if use_cos:
        med = sk.median(0).values
        Dc = 1 - (sk @ med) / (sk.norm(dim=1) * med.norm() + 1e-12)
        O += -torch.log(1 - ecdf(Dc) + 1.0 / (nv + 1))
    # (1b) two-sided check: colluding clients that send (near-)identical updates form a cluster far
    # tighter than honest non-IID clients ever do, which the Krum/cosine terms above *reward*.
    # Robust z-score of log(nearest-neighbour distance / median distance); only the low tail counts.
    if o.get("close", True) and nv >= 5:
        D = pairwise_sqdist(sk).sqrt()
        D.fill_diagonal_(float("inf"))
        rel = D.min(1).values / (D[torch.isfinite(D)].view(nv, nv - 1).median(1).values + 1e-12)
        lr = rel.clamp_min(1e-12).log()
        mad = 1.4826 * (lr - lr.median()).abs().median() + 1e-6
        z = (lr - lr.median()) / mad
        close_pen = o.get("close_w", 1.0) * torch.relu(-z - o.get("close_z", 2.0))
        O += close_pen
        info["close_flagged"] = idx[close_pen > 0].tolist()
    # (1c) reputation: exponential moving average of each client's past outlier scores
    # (norm-gate rejections count as the maximum score), added to this round's score.
    rank_score = O
    if o.get("rep", True):
        st = ctx["state"]
        rep = st.get("rep")
        if rep is None:
            rep = torch.zeros(n, device=dev)
        rank_score = O + o.get("rep_w", 1.0) * rep[idx]
        cur = torch.full((n,), math.log(nv + 1), device=dev)
        cur[idx] = O.clamp_max(math.log(nv + 1))
        beta = o.get("rep_beta", 0.7)
        st["rep"] = beta * rep + (1 - beta) * cur
    M = max(min(n - f, nv), 1)
    order = torch.argsort(rank_score + 1e-6 * torch.arange(nv, device=dev))     # deterministic tie-break
    acc = order[:M]
    # masked protocol: weights cannot be applied to integer-masked codes -> equal weights within buckets
    w = torch.full((M,), 1.0 / M, device=dev) if masked else torch.softmax(-gamma * rank_score[acc], 0)
    info["accepted"] = idx[acc].tolist()

    # ---- (2) bucketed unmasking + coordinate-wise median across buckets
    if not use_bucket or M < B:
        return (w[:, None] * V[acc]).sum(0), info
    gen = torch.Generator().manual_seed(int(ctx["round_seed"]) + 7)
    perm = torch.randperm(M, generator=gen).to(dev)
    means = []
    for chunk in torch.tensor_split(perm, B):
        ww = w[chunk] / w[chunk].sum()
        means.append((ww[:, None] * V[acc[chunk]]).sum(0))
    return torch.stack(means).median(0).values, info


AGGREGATORS = {
    "fedavg": agg_fedavg, "median": agg_median, "trimmed_mean": agg_trimmed_mean, "multikrum": agg_multikrum,
    "dos": agg_dos, "fltrust": agg_fltrust, "fedshield": agg_fedshield, "qmkcm": agg_qmkcm,
}
