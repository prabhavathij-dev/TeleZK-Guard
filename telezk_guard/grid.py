"""Grid runner with sharding (one shard per GPU) and resume.

  python -m telezk_guard.grid --plan pilot --dataset ptbxl --shard 0 --nshards 2 --out /kaggle/working/results
"""
import argparse
import hashlib
import itertools
import json
import os
import time
import traceback

PLANS = {
    # quick end-to-end check of every component (1 seed, short)
    "pilot": dict(methods=["fedavg_fp32", "telezk_fl", "multikrum", "dos", "fltrust", "fedshield", "telezk_guard"],
                  attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                  alphas=[0.5], seeds=[0], over=dict(rounds=10, eval_every=5)),
    # CheXpert pilot (heavier model): fewer methods, 20k training images
    "pilot_cx": dict(methods=["fedavg_fp32", "telezk_fl", "dos", "fltrust", "fedshield", "telezk_guard"],
                     attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                     alphas=[0.5], seeds=[0], over=dict(rounds=10, eval_every=5)),
    # ---- main experiment grids (3 seeds) ----
    # Table 2, PTB-XL: 7 methods x 5 attacks x 3 seeds, 50 rounds
    "main": dict(methods=["telezk_guard", "fedavg_fp32", "telezk_fl", "multikrum", "dos", "fltrust", "fedshield"],
                 attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                 alphas=[0.5], seeds=[0, 1, 2], over={}),
    # defence-aware adaptive attack (colluders spread out to evade the two-sided closeness check)
    "adaptive": dict(methods=["telezk_guard", "multikrum", "dos", "fltrust"], attacks=["krum_spread"], byz=[0.4],
                     alphas=[0.5], seeds=[0, 1, 2], over={}),
    # Table 6 ablations (2 seeds)
    "ablation": dict(methods=["guard_v1", "guard_no_close", "guard_no_rep", "guard_no_norm", "guard_no_bucket"],
                     attacks=["label_flip", "krum_adaptive", "qbackdoor"], byz=[0.4], alphas=[0.5], seeds=[0, 1],
                     over={}),
    # CheXpert (reduced: 128 px, 10k images, 30 rounds, 5 methods)
    "main_cx": dict(methods=["telezk_guard", "fedavg_fp32", "telezk_fl", "dos", "fltrust"],
                    attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                    alphas=[0.5], seeds=[0, 1, 2], over=dict(rounds=30)),
    # ---- parallel notebook B: reduced Fig. 2 sweep + sensitivity, ~8 GPU-h ----
    # Fig. 2: Byzantine fraction 0.2 / 0.3 (0 = 'none' and 0.4 come from "main"), 2 seeds
    "sweep_lite": dict(methods=["telezk_guard", "fedavg_fp32", "multikrum", "fltrust"],
                       attacks=["sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.2, 0.3], alphas=[0.5],
                       seeds=[0, 1], over={}),
    # sketch dimension (d_sk = 64 is the main method) under the anti-Krum attack, 2 seeds
    "sens_lite": dict(methods=["guard_dsk16", "guard_dsk32", "guard_dsk128"], attacks=["krum_adaptive"], byz=[0.4],
                      alphas=[0.5], seeds=[0, 1], over={}),
    # non-IID strength (alpha = 0.5 comes from "main") under the anti-Krum attack, 2 seeds
    "alpha_lite": dict(methods=["telezk_guard", "fltrust", "multikrum"], attacks=["krum_adaptive"], byz=[0.4],
                       alphas=[0.1, 1.0], seeds=[0, 1], over={}),
    # ---- additional grids: masked configuration, CheXpert baselines, DOS alpha sweep ----
    # (1) masked-protocol-compatible training: shared per-layer scale + unweighted bucket means, PTB-XL, 3 seeds
    "masked": dict(methods=["telezk_guard_masked"],
                   attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                   alphas=[0.5], seeds=[0, 1, 2], over={}),
    # (2a) missing CheXpert baselines (same settings as main_cx)
    "cx_fill": dict(methods=["multikrum", "fedshield"],
                    attacks=["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.4],
                    alphas=[0.5], seeds=[0, 1, 2], over=dict(rounds=30)),
    # (2b) missing DOS cells of the non-IID sweep (same settings as alpha_lite)
    "alpha_dos": dict(methods=["dos"], attacks=["krum_adaptive"], byz=[0.4], alphas=[0.1, 1.0], seeds=[0, 1],
                      over={}),
    # full versions (not run)
    "byzsweep": dict(methods=["fedavg_fp32", "dos", "fltrust", "fedshield", "telezk_guard"],
                     attacks=["label_flip", "sign_flip", "krum_adaptive", "qbackdoor"], byz=[0.1, 0.2, 0.3, 0.45],
                     alphas=[0.5], seeds=[0, 1, 2], over={}),
    "sensitivity": dict(methods=["dos", "telezk_guard", "guard_dsk16", "guard_dsk32", "guard_dsk128"],
                        attacks=["krum_adaptive"], byz=[0.4], alphas=[0.1, 0.3, 0.5, 1.0], seeds=[0, 1, 2], over={}),
}


# Q-MKCM variants whose behaviour changed with the capped norm gate (2026-11-17). The revision tag
# enters the job key, so their earlier (strict-gate) results are re-run and filtered from summaries;
# guard_v1 (strict gate, by design) and guard_no_norm (no gate) are unaffected and keep their keys.
GUARD_REV = {"telezk_guard": 2, "guard_no_close": 2, "guard_no_rep": 2, "guard_no_bucket": 2,
             "guard_euc_only": 2, "guard_dsk16": 2, "guard_dsk32": 2, "guard_dsk128": 2}


def jobs(plan, dataset, extra):
    p = PLANS[plan]
    for m, a, b, al, s in itertools.product(p["methods"], p["attacks"], p["byz"], p["alphas"], p["seeds"]):
        if a == "none" and b != p["byz"][0]:
            continue
        cfg = {**dict(dataset=dataset, method=m, attack=a, byz_frac=b, alpha=al, seed=s), **p["over"], **extra}
        if m in GUARD_REV:
            cfg["guard_rev"] = GUARD_REV[m]
        key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        yield key, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="pilot"); ap.add_argument("--dataset", default="ptbxl")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="/kaggle/working/results"); ap.add_argument("--extra", default="{}")
    ap.add_argument("--data_kw", default="{}")
    ap.add_argument("--deadline", type=float, default=0, help="unix time; no job starts unless it can finish")
    ap.add_argument("--est_minutes", type=float, default=20, help="initial per-job duration estimate")
    a = ap.parse_args()
    extra, data_kw = json.loads(a.extra), json.loads(a.data_kw)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f"{a.plan}_{a.dataset}_shard{a.shard}.jsonl")
    done = set()
    for fn in os.listdir(a.out):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(a.out, fn)):
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass
    from .data import load_dataset
    from .fl import run
    data = load_dataset(a.dataset, **data_kw)
    todo = [(k, c) for i, (k, c) in enumerate(jobs(a.plan, a.dataset, extra)) if i % a.nshards == a.shard]
    print(f"[grid] shard {a.shard}/{a.nshards}: {len(todo)} jobs, {sum(k in done for k, _ in todo)} already done",
          flush=True)
    est, seen = a.est_minutes * 60, []          # per-job estimate: initial guess, then the slowest job seen
    for k, cfg in todo:
        if k in done:
            continue
        if a.deadline and time.time() + 1.15 * est > a.deadline:
            print(f"[grid] stopping: next job would pass the session deadline (est {est/60:.0f} min)", flush=True)
            break
        t0 = time.time()
        try:
            r = run(cfg, data, log=lambda s: print(s, flush=True))
            r["key"] = k
            with open(out, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            seen.append(time.time() - t0); est = max(seen)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
