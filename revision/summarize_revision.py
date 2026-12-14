"""Turns the Kaggle run outputs into the values reported in the tables.

    python summarize_revision.py <folder with all_runs.csv and/or results/*.json> [...]

Prints, for each item, mean +- sd over seeds in the format used by the tables:
  (1) telezk_guard_masked on PTB-XL (5 settings, ASR for the backdoor), next to telezk_guard (main table)
  (2a) Multi-Krum and FedShield-style on CheXpert (Table 1 rows)
  (2b) DOS at alpha = 0.1 / 1.0 (non-IID sweep table)
  (3) clinical inversion (Table 4): SSIM / PSNR (CheXpert), waveform cosine / SNR (PTB-XL)
Nothing is written to the manuscript automatically.
"""
import glob
import json
import os
import sys

import pandas as pd

ATT = ["none", "label_flip", "sign_flip", "krum_adaptive", "qbackdoor"]
ATT_NAME = {"none": "No attack", "label_flip": "Label flip", "sign_flip": "Sign flip",
            "krum_adaptive": "Attack on Krum", "qbackdoor": "Trigger backdoor"}


def ms(v):
    v = v.dropna()
    if len(v) == 0:
        return "--"
    return f"{v.mean():.3f} \\pm {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def load_runs(folders):
    rows = []
    for fo in folders:
        for fn in glob.glob(os.path.join(fo, "**", "all_runs.csv"), recursive=True):
            rows.append(pd.read_csv(fn))
        for fn in glob.glob(os.path.join(fo, "**", "*.jsonl"), recursive=True):
            for line in open(fn):
                r = json.loads(line); c = r["config"]
                rows.append(pd.DataFrame([dict(file=os.path.basename(fn).rsplit("_", 2)[0], dataset=c["dataset"],
                                               method=c["method"], attack=c["attack"], byz=c["byz_frac"], alpha=c["alpha"],
                                               seed=c["seed"], auroc=r["final"]["auroc"], asr=r["final"].get("asr"),
                                               byz_acc=r["detection"].get("byz_accepted"),
                                               hon_rej=r["detection"].get("honest_rejected"),
                                               sat=r["detection"].get("saturated_frac"))]))
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    return df.drop_duplicates(subset=["dataset", "method", "attack", "byz", "alpha", "seed"], keep="last")


def table_row(df, method, dataset):
    g = df[(df.method == method) & (df.dataset == dataset) & (df.alpha == 0.5) & ((df.byz - 0.4).abs() < 1e-9)]
    cells = [ms(g[g.attack == a].auroc) for a in ATT]
    asr = g[g.attack == "qbackdoor"].asr.dropna()
    attacked = g[g.attack.isin(ATT[1:])].groupby("seed").auroc.mean()
    seeds = sorted(g.seed.unique().tolist())
    return (f"{method:22s} & " + " & ".join(f"${c}$" for c in cells)
            + f" & ${asr.mean():.1f}$" * (len(asr) > 0) + f" & ${attacked.mean():.3f}$  % seeds={seeds}")


def main(folders):
    df = load_runs(folders)
    if len(df):
        print("\n(1) masked-compatible training, PTB-XL  [AUROC per setting | backdoor ASR % | mean over attacks]")
        print("    columns:", ", ".join(ATT_NAME[a] for a in ATT))
        for m in ["telezk_guard_masked", "telezk_guard"]:
            if (df.method == m).any():
                print(table_row(df, m, "ptbxl"))
        if "sat" in df and df[df.method == "telezk_guard_masked"].sat.notna().any():
            print("    mean fraction of (client, layer) pairs saturating at +-127:",
                  df[df.method == "telezk_guard_masked"].groupby("attack").sat.mean().round(3).to_dict())
        print("\n(2a) CheXpert baselines")
        for m in ["multikrum", "fedshield"]:
            if ((df.method == m) & (df.dataset == "chexpert")).any():
                print(table_row(df, m, "chexpert"))
        print("\n(2b) DOS under the attack on Krum, PTB-XL, by alpha")
        g = df[(df.method == "dos") & (df.attack == "krum_adaptive") & (df.dataset == "ptbxl") & ((df.byz - 0.4).abs() < 1e-9)]
        for al in (0.1, 0.5, 1.0):
            v = g[g.alpha == al]
            if len(v):
                print(f"    alpha={al}: ${ms(v.auroc)}$  (seeds {sorted(v.seed.unique().tolist())})")
    for fo in folders:
        for fn in sorted(glob.glob(os.path.join(fo, "**", "inv2_*_clinical_full.json"), recursive=True)):
            r = json.load(open(fn)); d = pd.DataFrame(r["rows"])
            cols = [c for c in ("ssim", "psnr", "wave_cos", "snr_db") if c in d]
            print(f"\n(3) {os.path.basename(fn)}  d={r['d']:,}  calibration={r['chosen']}  targets={d.target.nunique()}")
            agg = d.groupby("condition")[cols].agg(["mean", "std"]).round(3)
            print(agg.reindex([c for c in ["fp32", "int8", "sketch", "bucket4", "unrelated"] if c in agg.index]).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
