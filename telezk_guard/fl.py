"""Federated simulation of TeleZK-Guard and baselines.

One call to `run(cfg)` = one (dataset, method, attack, byz_frac, alpha, seed) experiment.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


def parameters_to_vector(params):
    """Logical-order flatten that also works for channels_last parameters
    (torch.nn.utils.parameters_to_vector uses .view(-1) and fails on them)."""
    return torch.cat([p.detach().reshape(-1) for p in params])


@torch.no_grad()
def vector_to_parameters(vec, params):
    """Copying setter. (torch.nn.utils.vector_to_parameters makes params *views* of vec,
    so local training would silently overwrite the global model in place.)"""
    o = 0
    for p in params:
        n = p.numel()
        p.copy_(vec[o:o + n].view_as(p)); o += n

from . import attacks as A
from .aggregators import AGGREGATORS
from .data import dirichlet_partition
from .models import build_model
from .quant import dequantize_int8, layer_slices, quantize_int8

# method -> (aggregator, int8 updates?, qmkcm options)
METHODS = {
    "fedavg_fp32": ("fedavg", False, None),
    "telezk_fl": ("fedavg", True, None),          # INT8 FedAvg, no robustness (TeleZK-FL, Obj. 2)
    "multikrum": ("multikrum", True, None),
    "median": ("median", True, None),
    "trimmed_mean": ("trimmed_mean", True, None),
    "dos": ("dos", True, None),
    "fltrust": ("fltrust", True, None),
    "fedshield": ("fedshield", True, None),
    "telezk_guard": ("qmkcm", True, {}),
    # masked-protocol-compatible variant (revision 2): shared public per-layer scale delta_l = tau_inf_l / 127 from
    # the previous round, gate statistics from the unclipped rounded codes, unweighted 4-client bucket means
    "telezk_guard_masked": ("qmkcm", True, {"masked": True}),
    # ablations (Table 6)
    "guard_no_norm": ("qmkcm", True, {"norm": False}),
    "guard_euc_only": ("qmkcm", True, {"cos": False}),
    "guard_no_bucket": ("qmkcm", True, {"bucket": False}),
    "guard_no_close": ("qmkcm", True, {"close": False}),
    "guard_no_rep": ("qmkcm", True, {"rep": False}),
    "guard_v1": ("qmkcm", True, {"close": False, "rep": False, "gate": "strict"}),  # original Q-MKCM
    "guard_dsk16": ("qmkcm", True, {"d_sk": 16}),
    "guard_dsk32": ("qmkcm", True, {"d_sk": 32}),
    "guard_dsk128": ("qmkcm", True, {"d_sk": 128}),
}

DEFAULTS = dict(dataset="ptbxl", method="telezk_guard", attack="none", byz_frac=0.4, alpha=0.5, K=20,
                rounds=50, local_steps=50, local_epochs=None, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=0,
                eval_every=5, amp=True, pretrained=True, server_lr=1.0)


def _prep(x, kind):
    if kind == "image":
        return (x.float() / 255.0 - 0.5) / 0.25
    return x.float()


@torch.no_grad()
def evaluate(model, data, dev, bs=512, attack=None):
    from sklearn.metrics import f1_score, roc_auc_score
    model.eval()
    ps = []
    for a in range(0, len(data.x_test), bs):
        x = _prep(data.x_test[a:a + bs].to(dev, non_blocking=True), data.kind)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            ps.append(torch.sigmoid(model(x).float()).cpu())
    p = torch.cat(ps).numpy(); y = data.y_test.numpy()
    aucs = [roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    out = {"auroc": float(np.mean(aucs)), "auroc_per_class": [float(a) for a in aucs],
           "macro_f1": float(f1_score(y, p > 0.5, average="macro", zero_division=0))}
    # Backdoor success rate, measured for EVERY run (attack-free runs give the trigger's baseline
    # false-positive rate). Counted only on test images whose target label is negative AND whose
    # clean prediction is negative, so it measures flips caused by the trigger alone.
    tgt = A.BACKDOOR_TARGET
    idx = torch.from_numpy(np.where((y[:, tgt] == 0) & (p[:, tgt] < 0.5))[0])
    hits = 0
    for a in range(0, len(idx), bs):
        xb = A.add_trigger(data.x_test[idx[a:a + bs]], data.kind).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            hits += (torch.sigmoid(model(_prep(xb, data.kind)).float())[:, tgt] > 0.5).sum().item()
    out["asr"] = 100.0 * hits / max(len(idx), 1)
    model.train()
    return out


def local_train(model, x, y, idx, cfg, dev, kind, attack=None):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    on = cfg["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=on) if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=on)
    idx = torch.as_tensor(idx, device=x.device)
    bs = min(cfg["batch_size"], len(idx))

    def batches():
        if cfg.get("local_steps"):                    # fixed number of SGD steps per round (all methods)
            n_steps, perm, a = cfg["local_steps"], idx[torch.randperm(len(idx), device=idx.device)], 0
            for _ in range(n_steps):
                if a + bs > len(perm):
                    perm, a = idx[torch.randperm(len(idx), device=idx.device)], 0
                yield perm[a:a + bs]; a += bs
        else:                                          # epoch-based (step count grows with client size)
            for _ in range(cfg["local_epochs"]):
                perm = idx[torch.randperm(len(idx), device=idx.device)]
                for a in range(0, len(perm), bs):
                    if len(perm) - a >= 2:
                        yield perm[a:a + bs]

    for b in batches():
        xb, yb = x[b], y[b]
        if attack is not None:
            xb, yb = A.poison_batch(xb, yb, attack, kind)
        xb, yb = _prep(xb.to(dev, non_blocking=True), kind), yb.to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=cfg["amp"] and dev.type == "cuda"):
            loss = F.binary_cross_entropy_with_logits(model(xb).float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()


def run(cfg: dict, data=None, log=print):
    cfg = {**DEFAULTS, **cfg}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    agg_name, use_int8, qopts = METHODS[cfg["method"]]
    t0 = time.time()

    # data on device (uint8 images ~2 GB for 40k@224; ECG fp16 ~0.4 GB)
    x_tr = data.x_train.to(dev) if dev.type == "cuda" else data.x_train
    y_tr = data.y_train.to(dev) if dev.type == "cuda" else data.y_train
    parts = dirichlet_partition(data.y_train.numpy(), cfg["K"], cfg["alpha"], cfg["seed"])
    n_k = torch.tensor([len(p) for p in parts], dtype=torch.float32, device=dev)
    K = cfg["K"]
    f = int(math.floor(cfg["byz_frac"] * K + 1e-9)) if cfg["attack"] != "none" else 0
    rng = np.random.default_rng(1000 + cfg["seed"])
    byz = np.zeros(K, bool); byz[rng.choice(K, f, replace=False)] = True
    byz_t = torch.from_numpy(byz).to(dev)
    f_assumed = int(math.floor(cfg["byz_frac"] * K + 1e-9))      # server's public Byzantine bound

    model = build_model(cfg["dataset"], len(data.classes), pretrained=cfg["pretrained"]).to(dev)
    if dev.type == "cuda" and data.kind == "image":
        model = model.to(memory_format=torch.channels_last)
    slices = layer_slices(model)
    g = parameters_to_vector(model.parameters()).detach().clone()
    d = g.numel()
    log(f"[run] {cfg['dataset']} {cfg['method']} {cfg['attack']} f={f}/{K} alpha={cfg['alpha']} seed={cfg['seed']} "
        f"d={d:,} sizes={[len(p) for p in parts]}")

    state, curve, det = {}, [], {"byz_accepted": [], "honest_rejected": [], "data_coverage": []}
    work = copy.deepcopy(model)
    for t in range(cfg["rounds"]):
        U = torch.empty(K, d, device=dev)
        linf = torch.empty(K, len(slices), device=dev)
        for k in range(K):
            vector_to_parameters(g, work.parameters())
            atk = cfg["attack"] if byz[k] and cfg["attack"] in ("label_flip", "qbackdoor") else None
            local_train(work, x_tr, y_tr, parts[k], cfg, dev, data.kind, attack=atk)
            U[k] = parameters_to_vector(work.parameters()).detach() - g
        U = A.craft_updates(U, byz_t, cfg["attack"], f_assumed)
        l2_pre = None
        if use_int8 and (qopts or {}).get("masked"):
            # shared scale: delta_l = tau_inf_l / 127 with the public bound of the previous round (round 0: the
            # same in-round calibration the gate uses). Clients disclose L2 and per-layer L-inf of the *unclipped*
            # rounded codes (proved in-circuit in the protocol); they transmit the clipped INT8 codes.
            lmax = torch.stack([U[:, a:b].abs().amax(1) for a, b in slices], 1)          # (K, L) FP32 layer maxima
            tinf = state.get("tauinf")
            if tinf is None:
                q_inf = min((K + f_assumed) / (2.0 * K), 0.9)
                tinf = qopts.get("tauinf_mult", 2.0) * lmax.quantile(q_inf, dim=0)
            delta_l = torch.clamp(tinf, min=1e-8) / 127.0
            # disclosed statistics (Eq. 3 of the paper), all on the clipped codes that are actually aggregated:
            # L2 norm of the dequantized codes, layer maxima, and saturation indicators I_kl = 1[max|code| = 127]
            l2_pre = torch.zeros(K, device=dev)
            sat = torch.zeros(K, len(slices), dtype=torch.bool, device=dev)
            for i, (a, b) in enumerate(slices):
                code = torch.round(U[:, a:b] / delta_l[i]).clamp_(-127, 127)
                cmax = code.abs().amax(1)
                sat[:, i] = cmax >= 127
                linf[:, i] = delta_l[i] * cmax
                l2_pre += (delta_l[i] ** 2) * code.pow(2).sum(1)
                U[:, a:b] = delta_l[i] * code                                               # dequantized clipped codes
            l2_pre = l2_pre.sqrt()
            det.setdefault("saturated_frac", []).append(float(sat.float().mean()))
        elif use_int8:                                 # clients transmit INT8 + per-layer scales
            for k in range(K):
                q, s = quantize_int8(U[k], slices)
                U[k] = dequantize_int8(q, s, slices)
                linf[k] = s * 127.0
        ctx = {"f": f_assumed, "weights": n_k, "state": state, "round_seed": cfg["seed"] * 100003 + t,
               "layer_linf": linf, "qmkcm": qopts or {}}
        if l2_pre is not None:
            ctx["l2_pre"] = l2_pre
            ctx["layer_sat"] = sat
        if agg_name == "fltrust":
            vector_to_parameters(g, work.parameters())
            ridx = np.arange(len(data.x_root))
            xr, yr = data.x_root.to(dev), data.y_root.to(dev)
            local_train(work, xr, yr, ridx, cfg if cfg.get("local_steps") else {**cfg, "local_epochs": 1}, dev, data.kind)
            ctx["root_update"] = parameters_to_vector(work.parameters()).detach() - g
        delta, info = AGGREGATORS[agg_name](U, ctx)
        g = g + cfg["server_lr"] * delta
        acc = info.get("accepted", info.get("selected"))
        if acc is not None:
            acc = set(acc)
            det["data_coverage"].append(float(sum(len(parts[k]) for k in acc if not byz[k]) /
                                              sum(len(parts[k]) for k in range(K) if not byz[k])))
        if acc is not None and f > 0:
            det["byz_accepted"].append(sum(1 for k in range(K) if byz[k] and k in acc) / f)
            det["honest_rejected"].append(sum(1 for k in range(K) if not byz[k] and k not in acc) / (K - f))
        if (t + 1) % cfg["eval_every"] == 0 or t + 1 == cfg["rounds"]:
            vector_to_parameters(g, model.parameters())
            m = evaluate(model, data, dev, attack=cfg["attack"])
            curve.append({"round": t + 1, **{k: v for k, v in m.items() if k != "auroc_per_class"}})
            log(f"  round {t + 1:3d} auroc={m['auroc']:.4f} f1={m['macro_f1']:.4f}"
                + (f" asr={m['asr']:.1f}%" if "asr" in m else "") + f"  ({time.time() - t0:.0f}s)")
        del U
    vector_to_parameters(g, model.parameters())
    final = evaluate(model, data, dev, attack=cfg["attack"])
    if cfg["attack"] == "qbackdoor":
        final["clean_auroc"] = final["auroc"]
    res = {"config": cfg, "final": final, "curve": curve, "d": d, "f": f, "byz_clients": byz.nonzero()[0].tolist(),
           "detection": {k: float(np.mean(v)) if v else None for k, v in det.items()},
           "seconds": time.time() - t0, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "pretrained": getattr(model, "pretrained_loaded", None)}
    return res
