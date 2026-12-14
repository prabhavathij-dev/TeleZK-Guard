"""Dataset loading, caching and non-IID Dirichlet partitioning for TeleZK-Guard.

Datasets (Kaggle inputs):
  * PTB-XL   : khyeh0719/ptb-xl-dataset   (100 Hz records, 12 x 1000)
  * CheXpert : ashery/chexpert            (CheXpert-v1.0-small)
  * synthetic: tiny random data for smoke tests (no files needed)

Everything is returned as in-memory tensors so that federated simulation can
index mini-batches directly on the GPU.
"""
from __future__ import annotations

import ast
import glob
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

PTBXL_CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
CHEXPERT_CLASSES = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]


@dataclass
class FedData:
    name: str
    x_train: torch.Tensor          # uint8 images (N,1,H,W) or float16 signals (N,12,T)
    y_train: torch.Tensor          # float32 (N,C) multi-label
    x_test: torch.Tensor
    y_test: torch.Tensor
    x_root: torch.Tensor           # small clean server set (FLTrust only)
    y_root: torch.Tensor
    classes: list
    kind: str                      # "image" | "signal"
    groups_train: np.ndarray       # patient ids (for patient-disjoint splits / info)


def _cached(path):
    """Return a usable cache path: the working copy, or one found in an attached Kaggle input
    (e.g. a previous version's output added via 'Add Input -> Notebook output')."""
    if not path:
        return None
    if os.path.exists(path):
        return path
    hit = _find([f"/kaggle/input/**/{os.path.basename(path)}"], max_depth=7)
    if hit:                       # carry the cache forward so the next version's output has it too
        import shutil
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(hit, path)
        return path
    return hit


def _find(pattern_list, max_depth=6):
    """Depth-limited search (a recursive ** glob would walk CheXpert's 220k files)."""
    for pat in pattern_list:
        root, name = pat.split("/**/")
        for depth in range(1, max_depth + 1):
            hits = glob.glob(os.path.join(root, *(["*"] * depth), name))
            if hits:
                return sorted(hits, key=len)[0]
    return None


# --------------------------------------------------------------------------- PTB-XL
def _read_wfdb16(base: str) -> np.ndarray:
    """Minimal WFDB reader for PTB-XL (format 16, 12 leads, gain 1000/mV)."""
    hea = open(base + ".hea").read().strip().splitlines()
    nsig, nsamp = int(hea[0].split()[1]), int(hea[0].split()[3])
    gains = []
    for line in hea[1:1 + nsig]:
        g = line.split()[2]
        gains.append(float(g.split("(")[0].split("/")[0]))
    raw = np.fromfile(base + ".dat", dtype="<i2")
    sig = raw.reshape(nsamp, nsig).astype(np.float32) / np.asarray(gains, np.float32)
    return sig.T  # (12, T)


def load_ptbxl(root_glob="/kaggle/input/**/ptbxl_database.csv", cache="/kaggle/working/cache/ptbxl.npz",
               n_root=200, seed=0):
    import pandas as pd
    hit = _cached(cache)
    if hit:
        z = np.load(hit, allow_pickle=True)
        X, Y, folds, pids = z["X"], z["Y"], z["folds"], z["pids"]
    else:
        csv = _find([root_glob])
        if csv is None:
            raise FileNotFoundError("ptbxl_database.csv not found under /kaggle/input. Attach khyeh0719/ptb-xl-dataset.")
        base_dir = os.path.dirname(csv)
        df = pd.read_csv(csv, index_col="ecg_id")
        df.scp_codes = df.scp_codes.apply(ast.literal_eval)
        scp = pd.read_csv(os.path.join(base_dir, "scp_statements.csv"), index_col=0)
        scp = scp[scp.diagnostic == 1]

        def to_super(codes):
            out = set()
            for c in codes:
                if c in scp.index and isinstance(scp.loc[c, "diagnostic_class"], str):
                    out.add(scp.loc[c, "diagnostic_class"])
            return out

        sup = df.scp_codes.apply(to_super)
        keep = sup.apply(len) > 0
        df, sup = df[keep], sup[keep]
        Y = np.zeros((len(df), 5), np.float32)
        for i, s in enumerate(sup):
            for c in s:
                Y[i, PTBXL_CLASSES.index(c)] = 1
        paths = [os.path.join(base_dir, f) for f in df.filename_lr]
        with ThreadPoolExecutor(16) as ex:
            sigs = list(ex.map(_read_wfdb16, paths))
        X = np.stack(sigs).astype(np.float16)
        folds = df.strat_fold.values.astype(np.int16)
        pids = df.patient_id.values.astype(np.int64)
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, X=X, Y=Y, folds=folds, pids=pids)
    tr, va, te = folds <= 8, folds == 9, folds == 10
    rng = np.random.default_rng(seed)
    root_idx = rng.choice(np.where(va)[0], size=min(n_root, va.sum()), replace=False)
    # per-lead standardisation with train statistics
    mu = X[tr].astype(np.float32).mean(axis=(0, 2), keepdims=True)
    sd = X[tr].astype(np.float32).std(axis=(0, 2), keepdims=True) + 1e-6
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float16)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return FedData("ptbxl", t(Xn[tr]), t(Y[tr]), t(Xn[te]), t(Y[te]), t(Xn[root_idx]), t(Y[root_idx]),
                   PTBXL_CLASSES, "signal", pids[tr])


# --------------------------------------------------------------------------- CheXpert
def _load_img(path, size):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def load_chexpert(root_glob="/kaggle/input/**/train.csv", size=224, n_train=40000, n_test=5000, n_root=200,
                  seed=0, cache="/kaggle/working/cache/chexpert_{n}_{s}.npz"):
    import pandas as pd
    cache = cache.format(n=n_train, s=size) if cache else None
    hit = _cached(cache)
    if hit:
        z = np.load(hit)
        Xtr, Ytr, Xte, Yte, Xro, Yro, gtr = (z[k] for k in ["Xtr", "Ytr", "Xte", "Yte", "Xro", "Yro", "gtr"])
    else:
        csv = _find([root_glob])
        if csv is None:
            raise FileNotFoundError("CheXpert train.csv not found. Attach ashery/chexpert.")
        csv_dir = os.path.dirname(csv)
        df = pd.read_csv(csv)
        df = df[df["Frontal/Lateral"] == "Frontal"].reset_index(drop=True)
        lab = df[CHEXPERT_CLASSES].fillna(0).replace(-1, 1).values.astype(np.float32)   # U-Ones
        pid = df.Path.str.extract(r"(patient\d+)")[0].values

        def resolve(p):
            for cand in (os.path.join(csv_dir, p), os.path.join(os.path.dirname(csv_dir), p),
                         os.path.join(csv_dir, p.split("/", 1)[1])):
                if os.path.exists(cand):
                    return cand
            raise FileNotFoundError(p)

        rng = np.random.default_rng(seed)
        upids = np.unique(pid)
        rng.shuffle(upids)
        # patient-disjoint split: test patients first, then train patients
        test_p, root_p = set(), set()
        pid_count = {p: c for p, c in zip(*np.unique(pid, return_counts=True))}
        acc = 0
        for p in upids:
            if acc >= n_test:
                break
            test_p.add(p); acc += pid_count[p]
        rest = [p for p in upids if p not in test_p]
        acc = 0
        for p in rest:
            if acc >= n_root:
                break
            root_p.add(p); acc += pid_count[p]
        is_te = np.isin(pid, list(test_p)); is_ro = np.isin(pid, list(root_p))
        tr_idx = np.where(~is_te & ~is_ro)[0]
        tr_idx = rng.choice(tr_idx, size=min(n_train, len(tr_idx)), replace=False)
        te_idx = np.where(is_te)[0][:n_test]; ro_idx = np.where(is_ro)[0][:n_root]

        def load(idx):
            with ThreadPoolExecutor(32) as ex:
                return np.stack(list(ex.map(lambda i: _load_img(resolve(df.Path[i]), size), idx)))[:, None]
        Xtr, Xte, Xro = load(tr_idx), load(te_idx), load(ro_idx)
        Ytr, Yte, Yro = lab[tr_idx], lab[te_idx], lab[ro_idx]
        gtr = np.array([int(p[7:]) for p in pid[tr_idx]])
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, Xro=Xro, Yro=Yro, gtr=gtr)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    return FedData("chexpert", t(Xtr), t(Ytr), t(Xte), t(Yte), t(Xro), t(Yro), CHEXPERT_CLASSES, "image", gtr)


# --------------------------------------------------------------------------- synthetic
def load_synthetic(kind="signal", n_train=2000, n_test=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = 5

    def make(n):
        y = (torch.rand(n, C, generator=g) < 0.3).float()
        if kind == "signal":
            x = torch.randn(n, 12, 250, generator=g) * 0.5
            x[:, :C, :] += y[:, :, None] * 1.0
            return x.half(), y
        x = torch.randint(0, 80, (n, 1, 64, 64), generator=g, dtype=torch.uint8)
        for c in range(C):
            x[y[:, c] > 0, :, 8 * c:8 * c + 8, :] += 120
        return x, y
    xtr, ytr = make(n_train); xte, yte = make(n_test); xro, yro = make(100)
    return FedData("synthetic_" + kind, xtr, ytr, xte, yte, xro, yro, [f"c{i}" for i in range(C)], kind,
                   np.arange(n_train))


def load_dataset(name, **kw):
    if name == "ptbxl":
        return load_ptbxl(**kw)
    if name == "chexpert":
        return load_chexpert(**kw)
    if name.startswith("synthetic"):
        return load_synthetic(kind=name.split("_")[1] if "_" in name else "signal", **kw)
    raise ValueError(name)


# --------------------------------------------------------------------------- partition
def dirichlet_partition(y: np.ndarray, K: int, alpha: float, seed: int, min_size: int = 10):
    """Label-skew Dirichlet partition over the *primary* diagnostic class.

    Multi-label samples are assigned the first positive class in canonical order
    (or an extra 'no finding' class); each class is split across K clients with
    proportions ~ Dir(alpha * 1_K).  alpha=inf gives an IID split.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if not np.isfinite(alpha):
        idx = rng.permutation(n)
        return [a for a in np.array_split(idx, K)]
    primary = np.where(y.sum(1) > 0, y.argmax(1), y.shape[1])
    for _ in range(100):
        parts = [[] for _ in range(K)]
        for c in np.unique(primary):
            ids = rng.permutation(np.where(primary == c)[0])
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(ids)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
    raise RuntimeError("could not satisfy min_size; increase alpha or reduce K")
