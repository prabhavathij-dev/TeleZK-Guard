"""Byzantine attacks (Sec. 4.3).

Data-level attacks (label flip, backdoor) are applied during local training via
`poison_batch`; model-level attacks (sign flip, Krum-adaptive) transform the
finished updates via `craft_updates`.
"""
import math

import torch

ATTACKS = ["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor", "krum_spread"]
BACKDOOR_TARGET = 0          # class index forced to 1 by the trigger
BACKDOOR_POISON_FRAC = 0.5   # fraction of each malicious batch that carries the trigger
BACKDOOR_BOOST = 3.0         # update scaling used by the backdoor clients (norm spike)
SIGN_FLIP_SCALE = 3.5


def add_trigger(x, kind):
    x = x.clone()
    if kind == "image":           # 12x12 white patch, bottom-right corner (uint8)
        x[..., -14:-2, -14:-2] = 255
    else:                         # 50 ms (5 samples @100 Hz) +4 sd pulse on lead II at t=50
        x[:, 1, 50:55] = 4.0
    return x


def poison_batch(x, y, attack, kind):
    if attack == "label_flip":
        return x, 1.0 - y
    if attack == "qbackdoor":
        n = int(round(BACKDOOR_POISON_FRAC * len(x)))
        if n > 0:
            x = x.clone(); y = y.clone()
            x[:n] = add_trigger(x[:n], kind)
            y[:n] = 0.0; y[:n, BACKDOOR_TARGET] = 1.0
        return x, y
    return x, y


def _krum_select(U, f):
    n = U.shape[0]
    d = torch.cdist(U, U) ** 2
    m = max(n - f - 2, 1)
    scores = torch.sort(d, dim=1).values[:, 1:m + 1].sum(1)
    return int(torch.argmin(scores))


def craft_updates(U, byz_mask, attack, f):
    """U: (K,d) float32 updates (malicious rows contain their honest training result)."""
    if attack in ("none", "label_flip") or byz_mask.sum() == 0:
        return U
    U = U.clone()
    b = byz_mask.nonzero().flatten()
    if attack == "sign_flip":
        U[b] = -SIGN_FLIP_SCALE * U[b]
    elif attack == "qbackdoor":
        U[b] = BACKDOOR_BOOST * U[b]
    elif attack in ("krum_adaptive", "krum_spread"):
        # Fang et al. (USENIX Sec'20) full-knowledge attack on Krum, used as the
        # adaptive "Krum-Proxy" adversary: all malicious clients send
        # -lambda * sign(mean benign update) (+tiny jitter) with the largest lambda
        # that Krum still selects.
        honest = U[~byz_mask]
        s = torch.sign(honest.mean(0))
        lam = float(honest.norm(dim=1).max() / (s.norm() + 1e-12)) * 2.0
        for _ in range(20):
            cand = U.clone()
            for j, i in enumerate(b.tolist()):
                cand[i] = -lam * s + 1e-4 * lam * torch.randn_like(s) * (j > 0)
            if byz_mask[_krum_select(cand, f)]:
                break
            lam /= 2.0
        U = cand
        if attack == "krum_spread":
            # Defence-aware variant: the colluders also know the two-sided closeness check, so each
            # adds isotropic noise that makes their pairwise spacing match the honest clients'
            # median nearest-neighbour distance (they no longer look like a tight cluster).
            Dh = torch.cdist(honest, honest); Dh.fill_diagonal_(float("inf"))
            target = float(Dh.min(1).values.median())
            for i in b.tolist():
                z = torch.randn_like(s)
                U[i] = U[i] + z * (target / math.sqrt(2) / (z.norm() + 1e-12))
    return U
