"""Independent security check of the three TeleZK-Guard lattice parameter sets with the
lattice estimator of Albrecht et al. (https://github.com/malb/lattice-estimator).

Requires SageMath. Easiest route (Docker Desktop running):

    cd TeleZK-Guard/revision
    git clone https://github.com/malb/lattice-estimator.git
    docker run --rm -v "$PWD":/w -w /w sagemath/sagemath:latest sage -python lattice_estimator_check.py

Output: lattice_estimator_results.json (+ a printed summary).

Parameter sets (Methods, Layer 1-2):
  (1) RLWE masking term   a*s + p*e  over Z_q[X]/(X^2048+1). Since p = 8192 is invertible mod q, multiplying by
      p^{-1} gives a standard RLWE sample with the same secret and error, so the estimator is run on
      (n = 2048, ternary secret, discrete Gaussian error sigma = 3.2).
  (2) Module-LWE hiding of the commitment: A' r + e with A' in R_q^{4x4}, N = 1024 -> n = m = 4096.
  (3) Module-SIS binding of [A | A' | I] with l_inf bound beta' = 254, kappa*N = 4096 rows and
      (ceil(d/N) + 2 kappa) * N columns for ResNet-18 (d = 11,172,805).
"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lattice-estimator"))
from sage.all import oo  # noqa: E402
from estimator import LWE, SIS, ND, RC  # noqa: E402

Q = 8_380_417
SIGMA = 3.2
D_RESNET18 = 11_172_805
N, KAPPA, N_MASK = 1024, 4, 2048
BETA_INF = 254


def commit_of_estimator():
    try:
        return subprocess.check_output(["git", "-C", os.path.join(HERE, "lattice-estimator"), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def summarize(res):
    """{attack: {'rop': log2, 'beta': ..., ...}} -> JSON-friendly, plus core-SVP from the BKZ block size."""
    out = {}
    for name, cost in res.items():
        row = {}
        for k in ("rop", "red", "beta", "d", "eta", "zeta", "tag"):
            if k in cost:
                v = cost[k]
                try:
                    row[k] = float(math.log2(v)) if k in ("rop", "red") else (int(v) if k != "tag" else str(v))
                except Exception:
                    row[k] = str(v)
        if "beta" in row and isinstance(row["beta"], int):
            row["coreSVP_classical_bits"] = round(0.292 * row["beta"], 1)
            row["coreSVP_quantum_bits"] = round(0.265 * row["beta"], 1)
        out[name] = row
    return out


def main():
    results = {"estimator_commit": commit_of_estimator(), "q": Q, "sigma": SIGMA}
    Xs, Xe = ND.Uniform(-1, 1), ND.DiscreteGaussian(SIGMA)

    m_mask = N_MASK * math.ceil(D_RESNET18 / N_MASK)
    p_rlwe = LWE.Parameters(n=N_MASK, q=Q, Xs=Xs, Xe=Xe, m=m_mask, tag="RLWE masking N'=2048")
    p_mlwe = LWE.Parameters(n=KAPPA * N, q=Q, Xs=Xs, Xe=Xe, m=KAPPA * N, tag="MLWE hiding kappa*N=4096")
    p_rlwe_1024 = LWE.Parameters(n=N, q=Q, Xs=Xs, Xe=Xe, m=N * math.ceil(D_RESNET18 / N),
                                 tag="RLWE masking with N=1024 (rejected choice)")
    m_sis = (math.ceil(D_RESNET18 / N) + 2 * KAPPA) * N
    p_sis = SIS.Parameters(n=KAPPA * N, q=Q, length_bound=BETA_INF, m=m_sis, norm=oo, tag="MSIS binding")

    for key, p in [("rlwe_mask_2048", p_rlwe), ("mlwe_hiding_4096", p_mlwe), ("rlwe_mask_1024", p_rlwe_1024)]:
        print("\n=====", p.tag, "=====", flush=True)
        # core-SVP style (ADPS16 cost model): the model used in the manuscript
        rough = LWE.estimate.rough(p)
        results[key + "_rough_coreSVP"] = summarize(rough)
        # estimator default cost model (MATZOV), all applicable attacks
        try:
            full = LWE.estimate(p, deny_list=("arora-gb", "bkw"))
            results[key + "_full_default_model"] = summarize(full)
        except Exception as e:  # pragma: no cover
            results[key + "_full_default_model"] = {"error": repr(e)}

    print("\n=====", p_sis.tag, "=====", flush=True)
    for label, fn in [("sis_rough", getattr(SIS.estimate, "rough", None)), ("sis_full", SIS.estimate)]:
        if fn is None:
            continue
        try:
            results[label] = summarize(fn(p_sis))
        except Exception as e:  # pragma: no cover
            results[label] = {"error": repr(e)}

    out = os.path.join(HERE, "lattice_estimator_results.json")
    json.dump(results, open(out, "w"), indent=1, default=str)
    print("\nwrote", out)
    for k, v in results.items():
        if isinstance(v, dict):
            best = [(a, r.get("rop"), r.get("beta")) for a, r in v.items() if isinstance(r, dict)]
            print(f"{k:34s}", best)


if __name__ == "__main__":
    main()
