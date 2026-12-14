"""Server-side gradient inversion (second version, used for the reported results).

Changes from the first version (inversion.py), whose attack was too weak (SSIM 0.35 even on plaintext FP32):
  * signed-gradient Adam on the input, inputs clamped to the valid range (Geiping et al.);
  * a calibration step that picks the learning rate and total-variation weight giving the best
    reconstruction of the *unprotected* FP32 gradient, so that the attack is demonstrably working
    before any protection is evaluated;
  * a noise-floor row: similarity between the target and an unrelated test sample (no attack).

The attacker is deliberately strong: a single-sample gradient at initialization, label known.
Conditions (what the server observes):
  fp32      raw gradient                          sparse90  top-10% coordinates
  int8      per-layer INT8 gradient (TeleZK-FL)   dp_1e-2 / dp_1e-1  Gaussian noise on the gradient
  sketch    TeleZK-Guard per-client view: 64-dim noisy JL sketch (attacker matches the sketch)
  bucket4   TeleZK-Guard unmasked view: mean of a 4-client bucket (target + 3 unknown samples)
  unrelated noise floor: metric between the target and a different test sample
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .fl import _prep
from .inversion import Phi, psnr, ssim, tv
from .models import build_model
from .quant import layer_slices, qdq

CONDITIONS = ["fp32", "sparse90", "int8", "dp_1e-2", "dp_1e-1", "sketch", "bucket4"]


class SmallCNN(torch.nn.Module):
    """DLG-style probe model (sigmoid, strided convolutions) on which gradient inversion is known to work.
    2-D: 1 x 64 x 64 radiographs; 1-D: 12 x 1000 ECGs."""

    def __init__(self, kind, nc=5):
        super().__init__()
        nn = torch.nn
        if kind == "image":
            self.f = nn.Sequential(nn.Conv2d(1, 12, 5, 2, 2), nn.Sigmoid(), nn.Conv2d(12, 12, 5, 2, 2), nn.Sigmoid(),
                                   nn.Conv2d(12, 12, 5, 1, 2), nn.Sigmoid(), nn.Flatten(), nn.Linear(12 * 16 * 16, nc))
        else:
            self.f = nn.Sequential(nn.Conv1d(12, 12, 7, 2, 3), nn.Sigmoid(), nn.Conv1d(12, 12, 7, 2, 3), nn.Sigmoid(),
                                   nn.Conv1d(12, 12, 7, 1, 3), nn.Sigmoid(), nn.Flatten(), nn.Linear(12 * 250, nc))

    def forward(self, x):
        return self.f(x)
CLAMP = {"image": (-2.0, 2.0), "signal": (-8.0, 8.0)}     # model-input ranges


def _grad(model, x, y, create_graph=False):
    loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
    g = torch.autograd.grad(loss, list(model.parameters()), create_graph=create_graph)
    return torch.cat([t.reshape(-1) for t in g])


def attack(model, observed, y, shape, dev, kind, iters, lr, tv_w, phi=None, seed=0):
    gen = torch.Generator(device=dev).manual_seed(seed)
    xd = (0.5 * torch.randn(shape, device=dev, generator=gen)).requires_grad_(True)
    opt = torch.optim.Adam([xd], lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * .375), int(iters * .625), int(iters * .875)], 0.1)
    lo, hi = CLAMP[kind]
    for _ in range(iters):
        opt.zero_grad()
        g = _grad(model, xd, y, create_graph=True)
        if phi is not None:
            g = phi(g)
        loss = 1 - F.cosine_similarity(g, observed, dim=0) + tv_w * tv(xd)
        loss.backward()
        xd.grad.sign_()
        opt.step(); sched.step()
        with torch.no_grad():
            xd.clamp_(lo, hi)
    return xd.detach()


def metrics(x, xr, kind):
    if kind == "image":
        a, b = (x * 0.25 + 0.5).clamp(0, 1), (xr * 0.25 + 0.5).clamp(0, 1)
        return {"ssim": ssim(a, b), "psnr": psnr(a, b)}
    a, b = x.flatten(), xr.flatten()
    cos = F.cosine_similarity(a, b, dim=0).item()
    snr = 10 * math.log10(a.pow(2).sum().item() / max((a - b).pow(2).sum().item(), 1e-12))
    return {"wave_cos": cos, "snr_db": snr}


def run(dataset, data, n_targets=10, iters=3000, calib_iters=2000, d_sk=64, sk_noise=0.05, seed=0, log=print,
        out=None, probe="small", conditions=None):
    """probe='small': DLG-style CNN (images at 64x64); probe='clinical': the ResNets used in training."""
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(seed)
    conds = conditions or CONDITIONS
    if probe == "small":
        model = SmallCNN(data.kind, len(data.classes)).to(dev).eval()
    else:
        model = build_model(dataset, len(data.classes)).to(dev).eval()
    slices = layer_slices(model)
    d = sum(p.numel() for p in model.parameters())
    kind = data.kind
    key = "ssim" if kind == "image" else "wave_cos"
    rng = np.random.default_rng(seed)
    # targets: test samples with at least one positive label (an informative gradient)
    pos = np.where(data.y_test.numpy().sum(1) > 0)[0]
    idx = rng.choice(pos, n_targets + 5, replace=False)
    targets, others = [int(i) for i in idx[:n_targets]], [int(i) for i in idx[n_targets:]]
    def X(i):
        x = _prep(data.x_test[i:i + 1].to(dev), kind)
        if probe == "small" and kind == "image" and x.shape[-1] != 64:
            x = F.interpolate(x, size=(64, 64), mode="area")
        return x
    Y = lambda i: data.y_test[i:i + 1].to(dev)

    # ---- calibration on the unprotected gradient
    grid = [(lr, tvw) for lr in (0.1, 0.03) for tvw in ((1e-4, 1e-3, 1e-2) if kind == "image" else (0.0, 1e-4, 1e-3))]
    calib = []
    for lr, tvw in grid:
        vals = []
        for i in targets[:2]:
            g = _grad(model, X(i), Y(i)).detach()
            xr = attack(model, g, Y(i), X(i).shape, dev, kind, calib_iters, lr, tvw)
            vals.append(metrics(X(i), xr, kind)[key])
        calib.append({"lr": lr, "tv": tvw, key: float(np.mean(vals))})
        log(f"[calib {dataset}] lr={lr} tv={tvw}: {key}={np.mean(vals):.3f}")
    best = max(calib, key=lambda r: r[key])
    lr, tvw = best["lr"], best["tv"]
    log(f"[calib {dataset}] chosen lr={lr} tv={tvw}")

    phi = Phi(d, d_sk, dev) if "sketch" in conds else None
    rows = []
    for ti, i in enumerate(targets):
        x, y = X(i), Y(i)
        g = _grad(model, x, y).detach()
        # noise floor: an unrelated test sample
        rows.append({"target": i, "condition": "unrelated", **metrics(x, X(others[ti % len(others)]), kind), "seconds": 0.0})
        for cond in conds:
            t0 = time.time(); ph = None
            if cond == "fp32":
                obs = g
            elif cond == "sparse90":
                thr = g.abs().topk(max(1, g.numel() // 10)).values.min()      # top-10% threshold
                obs = torch.where(g.abs() >= thr, g, torch.zeros_like(g))
            elif cond == "int8":
                obs = qdq(g, slices)
            elif cond.startswith("dp_"):
                obs = g + float(cond[3:]) * torch.randn_like(g)
            elif cond == "sketch":
                s = phi(g)
                obs = s + sk_noise * (s.norm() / math.sqrt(d_sk)) * torch.randn_like(s); ph = phi
            elif cond == "bucket4":
                gs = [g] + [_grad(model, X(j), Y(j)).detach() for j in others[:3]]
                obs = torch.stack(gs).mean(0)
            xr = attack(model, obs, y, x.shape, dev, kind, iters, lr, tvw, phi=ph, seed=ti)
            m = metrics(x, xr, kind)
            rows.append({"target": i, "condition": cond, **m, "seconds": time.time() - t0})
            log(f"[inv {dataset}] target {ti} {cond:9s} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
        if out:
            json.dump({"probe": probe, "d": d, "calibration": calib, "chosen": best, "rows": rows}, open(out, "w"))
    return {"probe": probe, "d": d, "calibration": calib, "chosen": best, "rows": rows}


if __name__ == "__main__":
    # python -m telezk_guard.inversion2 <dataset> <data_kw json> <out_prefix>
    from .data import load_dataset
    ds, kw, out = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
    mode = sys.argv[4] if len(sys.argv) > 4 else "default"
    data = load_dataset(ds, **kw)
    lg = lambda s: print(s, flush=True)
    if mode == "clinical_full":
        # revision 2: the TeleZK-Guard views on the clinical ResNets (Table 4). Same attack, same calibration
        # protocol (best lr / TV weight on the unprotected FP32 gradient), 5 targets, plus the noise-floor row.
        run(ds, data, n_targets=5, iters=3000, calib_iters=1500, log=lg, out=f"{out}_clinical_full.json",
            probe="clinical", conditions=["fp32", "int8", "sketch", "bucket4"])
        sys.exit(0)
    # (a) small probe model: all conditions, 10 targets
    run(ds, data, n_targets=10, iters=1500, calib_iters=1000, log=lg, out=f"{out}_small.json", probe="small")
    # (b) clinical model: can an unprotected gradient be inverted at all? (fp32 vs the noise floor)
    run(ds, data, n_targets=3, iters=3000, calib_iters=1500, log=lg, out=f"{out}_clinical.json", probe="clinical",
        conditions=["fp32"])
