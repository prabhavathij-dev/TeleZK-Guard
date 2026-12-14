"""Lattice primitives used by TeleZK-Guard, implemented and timed in NumPy.

* Module-SIS (Ajtai) commitment c = A z + e (mod q) over R_q = Z_q[X]/(X^N+1),
  q = 65537, N = 1024, kappa = 4, computed with a negacyclic NTT (Eq. 4).
* Pairwise-cancelling additive masking of INT8 updates in Z_q (Eq. 5, PRG part),
  incl. bucket-level unmasking via revealed cross-bucket pair seeds.
* The RLWE term a*s + p*e of Eq. 5 with the paper's parameters, with an
  empirical decryption-failure measurement.
* Optional ML-KEM (Kyber) pairwise key agreement if `kyber-py` is installed.

Halo2 proving, Raspberry-Pi timing and Polygon zkEVM gas are NOT measured here.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np

Q = 65537
N = 1024
GEN = 3  # generator of Z_65537^*


def _bitrev(n):
    b = int(np.log2(n))
    return np.array([int(f"{i:0{b}b}"[::-1], 2) for i in range(n)])


class NTT:
    """Negacyclic NTT over Z_q[X]/(X^N+1), vectorised over a batch of polynomials."""

    def __init__(self, n=N, q=Q):
        self.n, self.q = n, q
        psi = pow(GEN, (q - 1) // (2 * n), q)
        assert pow(psi, n, q) == q - 1
        self.psi_pow = np.array([pow(psi, i, q) for i in range(n)], np.int64)
        psi_inv = pow(psi, q - 2, q)
        self.psi_inv_pow = np.array([pow(psi_inv, i, q) for i in range(n)], np.int64)
        self.n_inv = pow(n, q - 2, q)
        self.rev = _bitrev(n)
        w = pow(psi, 2, q); w_inv = pow(w, q - 2, q)
        self.tw, self.tw_inv = [], []
        m = 2
        while m <= n:
            wm, wmi = pow(w, n // m, q), pow(w_inv, n // m, q)
            self.tw.append(np.array([pow(wm, j, q) for j in range(m // 2)], np.int64))
            self.tw_inv.append(np.array([pow(wmi, j, q) for j in range(m // 2)], np.int64))
            m *= 2

    def _cyclic(self, a, tws):
        q, n = self.q, self.n
        a = a[..., self.rev].copy()
        m, s = 2, 0
        while m <= n:
            a = a.reshape(*a.shape[:-1], n // m, m)
            u = a[..., : m // 2]
            v = (a[..., m // 2:] * tws[s]) % q
            a = np.concatenate([(u + v) % q, (u - v) % q], axis=-1).reshape(*a.shape[:-2], n)
            m *= 2; s += 1
        return a

    def forward(self, a):
        return self._cyclic((a % self.q) * self.psi_pow % self.q, self.tw)

    def inverse(self, A):
        a = self._cyclic(A, self.tw_inv) * self.n_inv % self.q
        return a * self.psi_inv_pow % self.q


def negacyclic_schoolbook(a, b, q=Q):
    n = len(a); out = np.zeros(n, np.int64)
    for i in range(n):
        for j in range(n):
            k = i + j
            if k < n:
                out[k] = (out[k] + a[i] * b[j]) % q
            else:
                out[k - n] = (out[k - n] - a[i] * b[j]) % q
    return out


def shake_matrix(seed: bytes, rows: int, cols: int, n=N, q=Q):
    """Public matrix A (sampled directly in the NTT domain) expanded from SHAKE-256(seed)."""
    rng = np.random.Generator(np.random.Philox(int.from_bytes(hashlib.shake_256(seed).digest(16), "little")))
    return rng.integers(0, q, size=(rows, cols, n), dtype=np.int64)


class ModuleSISCommitter:
    def __init__(self, d, kappa=4, n=N, q=Q, sigma=3.2, seed=b"telezk-guard-A"):
        self.d, self.kappa, self.n, self.q, self.sigma = d, kappa, n, q, sigma
        self.m = -(-d // n)
        self.ntt = NTT(n, q)
        t = time.time()
        self.A_hat = shake_matrix(seed, kappa, self.m, n, q).astype(np.uint32)
        self.setup_s = time.time() - t

    def commit(self, z_int8: np.ndarray, rng=None, chunk=2048):
        rng = rng or np.random.default_rng()
        z = np.zeros(self.m * self.n, np.int64); z[: self.d] = z_int8.astype(np.int64)
        z = z.reshape(self.m, self.n) % self.q
        acc = np.zeros((self.kappa, self.n), np.int64)
        for a in range(0, self.m, chunk):
            zh = self.ntt.forward(z[a:a + chunk])                         # (c, n)
            Ah = self.A_hat[:, a:a + chunk, :].astype(np.int64)          # (kappa, c, n)
            acc = (acc + (Ah * zh[None]).sum(1)) % self.q
        c = self.ntt.inverse(acc)
        e = np.rint(rng.normal(0, self.sigma, size=c.shape)).astype(np.int64)
        return (c + e) % self.q

    def bytes(self):
        return self.kappa * self.n * 17 / 8


# --------------------------------------------------------------------------- masking
def prg(seed: bytes, d, q=Q):
    key = int.from_bytes(hashlib.sha256(seed).digest()[:16], "little")
    return np.random.Generator(np.random.Philox(key)).integers(0, q, size=d, dtype=np.int64)


def kem_pair_seeds(K):
    """Pairwise shared seeds. Uses ML-KEM-512 (kyber-py) if available, else os.urandom (simulated)."""
    seeds, t0, mode = {}, time.time(), "simulated(os.urandom)"
    try:
        from kyber_py.ml_kem import ML_KEM_512
        keys = [ML_KEM_512.keygen() for _ in range(K)]                # (ek, dk)
        for i in range(K):
            for j in range(i + 1, K):
                ss, ct = ML_KEM_512.encaps(keys[j][0])
                assert ML_KEM_512.decaps(keys[j][1], ct) == ss
                seeds[(i, j)] = ss
        mode = "ML-KEM-512 (kyber-py)"
    except Exception:
        for i in range(K):
            for j in range(i + 1, K):
                seeds[(i, j)] = os.urandom(32)
    return seeds, mode, time.time() - t0


def mask(x_int: np.ndarray, k: int, K: int, seeds, rnd: int, q=Q):
    m = np.zeros_like(x_int, dtype=np.int64)
    for j in range(K):
        if j == k:
            continue
        s = seeds[(min(k, j), max(k, j))] + rnd.to_bytes(4, "little")
        r = prg(s, len(x_int), q)
        m = (m + r) if k < j else (m - r)
    return (x_int.astype(np.int64) + m) % q


def unmask_bucket(masked: dict, bucket, K, seeds, rnd, q=Q):
    """Sum of masked inputs in `bucket`; masks between bucket members cancel, the
    cross-bucket pair masks are removed using revealed seeds (Bonawitz-style)."""
    tot = np.zeros_like(next(iter(masked.values())))
    for k in bucket:
        tot = (tot + masked[k]) % q
    reveals = 0
    for k in bucket:
        for j in range(K):
            if j in bucket or j == k:
                continue
            r = prg(seeds[(min(k, j), max(k, j))] + rnd.to_bytes(4, "little"), len(tot), q)
            tot = (tot - r) % q if k < j else (tot + r) % q
            reveals += 1
    tot = np.where(tot > q // 2, tot - q, tot)
    return tot, reveals


def rlwe_term_failure_rate(K=20, bucket=4, q=Q, p_plain=None, eta=2, n_coeff=1_000_000, seed=0):
    """Empirical decryption-failure rate of  sum_k (x_k + p*e_k) mod q  with the paper's
    p_plain = 256*K and centred-binomial errors (eta).  A failure is any coefficient
    whose centred value leaves (-q/2, q/2) so that x cannot be recovered mod p."""
    rng = np.random.default_rng(seed)
    p_plain = p_plain or 256 * K
    x = rng.integers(-127, 128, size=(bucket, n_coeff)).sum(0)
    e = (rng.binomial(2 * eta, 0.5, size=(bucket, n_coeff)) - eta).sum(0)
    v = x + p_plain * e
    fail = np.abs(v) >= q // 2
    return float(fail.mean()), int(p_plain)


# --------------------------------------------------------------------------- benchmark
def benchmark(d_list=(11_181_637, 3_840_000), K=20, bucket=4, reps=1, quick=False, log=print):
    out = {"kem": None, "per_model": {}}
    ntt = NTT()
    a = np.random.default_rng(1).integers(0, Q, 1024); b = np.random.default_rng(2).integers(0, Q, 1024)
    ok = np.array_equal(ntt.inverse(ntt.forward(a[None]) * ntt.forward(b[None]) % Q)[0], negacyclic_schoolbook(a, b))
    out["ntt_correct"] = bool(ok); log(f"[crypto] negacyclic NTT correct: {ok}")
    seeds, mode, kem_s = kem_pair_seeds(K)
    out["kem"] = {"mode": mode, "pairs": len(seeds), "seconds_all_pairs": kem_s}
    log(f"[crypto] pair seeds via {mode}: {kem_s:.2f}s for {len(seeds)} pairs")
    for d in d_list:
        rng = np.random.default_rng(0)
        z = rng.integers(-127, 128, size=d).astype(np.int8)
        com = ModuleSISCommitter(d)
        t = time.time(); c = com.commit(z, rng); t_commit = time.time() - t
        t = time.time(); c2 = com.commit(z, np.random.default_rng(0)); _ = time.time() - t
        # masking: one client and a bucket unmask (truncated length if quick)
        dd = min(d, 1_000_000) if quick else d
        xs = {k: rng.integers(-127, 128, size=dd) for k in range(K)}
        t = time.time(); m0 = mask(xs[0], 0, K, seeds, 1); t_mask = time.time() - t
        masked = {k: (m0 if k == 0 else mask(xs[k], k, K, seeds, 1)) for k in range(bucket)}
        t = time.time(); tot, reveals = unmask_bucket(masked, list(range(bucket)), K, seeds, 1); t_unmask = time.time() - t
        correct = bool(np.array_equal(tot, sum(xs[k] for k in range(bucket))))
        scale = d / dd
        res = {"d": d, "m_polys": com.m, "matrix_setup_s": com.setup_s, "commit_s": t_commit,
               "commit_bytes": com.bytes(), "mask_s_per_client": t_mask * scale,
               "bucket_unmask_s": t_unmask * scale, "bucket_unmask_correct": correct, "pair_seed_reveals": reveals,
               "payload_bytes": {"fp32": 4 * d, "int8": d, "masked_zq_17bit": d * 17 / 8, "jl_sketch_64": 64 * 4},
               "host": "kaggle-cpu" if os.path.exists("/kaggle") else "local"}
        out["per_model"][str(d)] = res
        log(f"[crypto] d={d:,}: commit {t_commit:.2f}s, mask {t_mask * scale:.2f}s/client, bucket unmask "
            f"{t_unmask * scale:.2f}s (correct={correct})")
    fr, p = rlwe_term_failure_rate(K=K, bucket=bucket)
    out["rlwe_term"] = {"p_plain": p, "q": Q, "eta": 2, "bucket": bucket, "coeff_failure_rate": fr}
    log(f"[crypto] RLWE term (p={p}, q={Q}): per-coefficient decryption failure rate {fr:.2e}")
    return out
