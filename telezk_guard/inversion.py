"""Server-side gradient inversion (Table 3).

The curious server sees what each protection mechanism lets it see and runs an
inverting-gradients attack (Geiping et al., cosine loss + TV prior, Adam):

  fp32        : the raw single-sample update
  sparse90    : top-10% coordinates only (DLCG setting)
  int8        : INT8 PTQ update (TeleZK-FL)
  dp_1e-2/1e-1: Gaussian noise added to the update
  sketch      : TeleZK-Guard per-client view = 64-dim noisy JL sketch only
  bucket4     : TeleZK-Guard unmasked view = mean of a 4-client bucket
                (attacker targets one member, others are unknown)

Label is assumed known (strongest attacker).  GGL needs a chest-X-ray StyleGAN
prior that is not available here, so it is not run.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from .fl import parameters_to_vector  # noqa: F401

from .fl import _prep
from .models import build_model
from .quant import layer_slices, qdq

CONDITIONS = ["fp32", "sparse90", "int8", "dp_1e-2", "dp_1e-1", "sketch", "bucket4"]


def _grad(model, x, y, create_graph=False):
    loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
    g = torch.autograd.grad(loss, list(model.parameters()), create_graph=create_graph)
    return torch.cat([t.reshape(-1) for t in g])


def ssim(a, b, C1=0.01 ** 2, C2=0.03 ** 2):
    """a,b: (1,1,H,W) in [0,1]. Gaussian-window SSIM."""
    k = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); k = k / k.sum()
    w = (k[:, None] * k[None, :])[None, None]
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2; sbb = F.conv2d(b * b, w) - mu_b ** 2; sab = F.conv2d(a * b, w) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(s.mean())


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def tv(x):
    if x.dim() == 4:
        return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
    return (x[..., 1:] - x[..., :-1]).abs().mean()


class Phi:
    def __init__(self, d, d_sk, dev, seed=123):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.P = (torch.randint(0, 2, (d_sk, d), generator=g, device=dev, dtype=torch.int8) * 2 - 1)
        self.scale = 1 / math.sqrt(d_sk)

    def __call__(self, v, chunk=1 << 21):
        out = 0
        for a in range(0, v.numel(), chunk):
            out = out + self.P[:, a:a + chunk].to(v.dtype) @ v[a:a + chunk]
        return out * self.scale


def attack(model, observed, y, shape, dev, kind, iters, phi=None, tv_w=1e-2, lr=0.1):
    xd = torch.randn(shape, device=dev, requires_grad=True)
    opt = torch.optim.Adam([xd], lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * .375), int(iters * .625), int(iters * .875)], 0.1)
    for _ in range(iters):
        opt.zero_grad()
        g = _grad(model, xd, y, create_graph=True)
        if phi is not None:
            g = phi(g)
        loss = 1 - F.cosine_similarity(g, observed, dim=0) + tv_w * tv(xd)
        loss.backward(); opt.step(); sched.step()
    return xd.detach()


def _to_unit(x, kind):
    if kind == "image":       # model input space -> [0,1]
        return (x * 0.25 + 0.5).clamp(0, 1)
    return x


def run_inversion(data, dataset, n_targets=10, iters=1000, d_sk=64, sk_noise=0.05, conditions=CONDITIONS,
                  seed=0, log=print):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = build_model(dataset, len(data.classes)).to(dev)
    model.eval()        # GroupNorm: no batch statistics involved
    slices = layer_slices(model)
    d = sum(p.numel() for p in model.parameters())
    phi = Phi(d, d_sk, dev) if "sketch" in conditions else None
    rng = np.random.default_rng(seed)
    targets = rng.choice(len(data.x_test), n_targets + 3, replace=False)
    rows = []
    for ti in range(n_targets):
        i = int(targets[ti])
        x = _prep(data.x_test[i:i + 1].to(dev), data.kind); y = data.y_test[i:i + 1].to(dev)
        g = _grad(model, x, y).detach()
        others = [int(j) for j in targets[n_targets:n_targets + 3]]
        for cond in conditions:
            t0 = time.time()
            ph = None
            if cond == "fp32":
                obs = g
            elif cond == "sparse90":
                thr = g.abs().kthvalue(int(0.9 * g.numel())).values
                obs = torch.where(g.abs() >= thr, g, torch.zeros_like(g))
            elif cond == "int8":
                obs = qdq(g, slices)
            elif cond.startswith("dp_"):
                obs = g + float(cond[3:]) * torch.randn_like(g)
            elif cond == "sketch":
                s = phi(g)
                obs = s + sk_noise * (s.norm() / math.sqrt(d_sk)) * torch.randn_like(s); ph = phi
            elif cond == "bucket4":
                gs = [g] + [_grad(model, _prep(data.x_test[j:j + 1].to(dev), data.kind),
                                  data.y_test[j:j + 1].to(dev)).detach() for j in others]
                obs = torch.stack(gs).mean(0)
            else:
                raise ValueError(cond)
            xr = attack(model, obs, y, x.shape, dev, data.kind, iters, phi=ph)
            a, b = _to_unit(x, data.kind), _to_unit(xr, data.kind)
            if data.kind == "image":
                m = {"ssim": ssim(a, b), "psnr": psnr(a, b)}
            else:
                cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
                snr = 10 * math.log10(a.pow(2).sum().item() / max((a - b).pow(2).sum().item(), 1e-12))
                m = {"wave_cos": cos, "snr_db": snr}
            rows.append({"target": i, "condition": cond, **m, "seconds": time.time() - t0})
            log(f"[inv] target {ti} {cond:9s} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return rows
