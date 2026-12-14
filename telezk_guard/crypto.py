"""Lattice primitives used by TeleZK-Guard, implemented and timed in NumPy.

* Module-SIS commitment c = A1 z + A2 r + e (mod q) over R_q = Z_q[X]/(X^N+1)
  (binding: MSIS; hiding: MLWE term A2 r + e), computed with a negacyclic NTT (Eq. 4).
* Full masking of Eq. 5: x + pairwise PRG masks + a*s + p*e (mod q), with bucket-level
  unmasking (cross-bucket seeds revealed, a*sum(s) removed, result decoded mod p).
* Parameters (revised 2026-11-18): q = 8380417 (= 2^23 - 2^13 + 1, NTT-friendly for N = 1024),
  p = 8192, ternary RLWE secrets, discrete Gaussian errors sigma = 3.2 truncated at |e| <= 19.
  Worst case K*127 + p*K*19 < q/2 for K <= 20, so unmasking can never fail.
  (The original q = 65537, p = 256K failed on ~5e-4 of coefficients; see crypto_q65537.py.)
* Optional ML-KEM (Kyber) pairwise key agreement if `kyber-py` is installed.

Halo2 proving, Raspberry-Pi timing and Polygon zkEVM gas are NOT measured here.
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np

Q = 8380417          # 2^23 - 2^13 + 1 (CRYSTALS-Dilithium prime), 2N | q - 1 for N = 1024
N = 1024
GEN = 10             # generator of Z_q^*
P_PLAIN = 8192       # plaintext modulus for the RLWE term, > 2 * K * 127 for K <= 20
SIGMA_E, B_E = 3.2, 19   # RLWE error: discrete Gaussian sigma = 3.2, truncated at 6 sigma
COEFF_BITS = 23
N_MASK = 2048       # ring dimension of the RLWE masking term (core-SVP ~302/274 bits classical/quantum)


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
        self.A2_hat = shake_matrix(seed + b"-hiding", kappa, kappa, n, q)   # hiding part (MLWE)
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
        r = rng.integers(-1, 2, size=(self.kappa, self.n)) % self.q            # ternary hiding randomness
        acc = (acc + (self.A2_hat * self.ntt.forward(r)[None]).sum(1)) % self.q
        c = self.ntt.inverse(acc)
        e = np.clip(np.rint(rng.normal(0, self.sigma, size=c.shape)), -B_E, B_E).astype(np.int64)
        return (c + e) % self.q

    def bytes(self):
        return self.kappa * self.n * COEFF_BITS / 8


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


class RLWEMasker:
    """The RLWE term of Eq. 5: client k adds a*s_k + p*e_k (s_k ternary, e_k truncated Gaussian).
    The server removes a*sum(s_k) over a bucket (sum of secrets reconstructed from Shamir shares,
    simulated here) and decodes the bucket sum modulo p."""

    def __init__(self, d, n=N_MASK, q=Q, p=P_PLAIN, seed=b"telezk-guard-a"):
        self.d, self.n, self.q, self.p = d, n, q, p
        self.m = -(-d // n)
        self.ntt = NTT(n, q)
        self.a_hat = shake_matrix(seed, 1, self.m, n, q)[0]                    # (m, n), NTT domain

    def _a_times(self, s, chunk=2048):
        sh = self.ntt.forward(s[None])[0]
        out = np.empty((self.m, self.n), np.int64)
        for a in range(0, self.m, chunk):
            out[a:a + chunk] = self.ntt.inverse((self.a_hat[a:a + chunk] * sh[None]) % self.q)
        return out.reshape(-1)[: self.d]

    def term(self, rng):
        s = rng.integers(-1, 2, size=self.n) % self.q
        e = np.clip(np.rint(rng.normal(0, SIGMA_E, size=self.d)), -B_E, B_E).astype(np.int64)
        return s, (self._a_times(s) + self.p * e) % self.q

    def decode(self, total_masked_free, s_sum):
        v = (total_masked_free - self._a_times(s_sum % self.q)) % self.q
        v = np.where(v > self.q // 2, v - self.q, v)                          # centred, |v| < q/2
        return ((v + self.p // 2) % self.p) - self.p // 2                     # sum of INT8 values


def worst_case_ok(K=20, q=Q, p=P_PLAIN, b_e=B_E):
    """Deterministic correctness: |sum x| + p |sum e| < q/2 and |sum x| < p/2 for up to K clients."""
    return (K * 127 + p * K * b_e < q // 2) and (K * 127 < p // 2)


def rlwe_term_failure_rate(K=20, bucket=4, q=65537, p_plain=None, eta=2, n_coeff=1_000_000, seed=0):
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
def benchmark(d_list=(11_172_805, 8_739_973), K=20, bucket=4, quick=False, log=print):
    """Times the commitment, full masking (PRG + RLWE term) and bucket unmasking/decoding."""
    out = {"params": {"q": Q, "N": N, "p_plain": P_PLAIN, "sigma_e": SIGMA_E, "B_e": B_E, "kappa": 4},
           "worst_case_correct_K20": worst_case_ok(K), "kem": None, "per_model": {}}
    ntt = NTT()
    a = np.random.default_rng(1).integers(0, Q, 1024); b = np.random.default_rng(2).integers(0, Q, 1024)
    ok = np.array_equal(ntt.inverse(ntt.forward(a[None]) * ntt.forward(b[None]) % Q)[0], negacyclic_schoolbook(a, b))
    out["ntt_correct"] = bool(ok); log(f"[crypto] q={Q}: negacyclic NTT correct: {ok}; worst-case bound holds: {out['worst_case_correct_K20']}")
    seeds, mode, kem_s = kem_pair_seeds(K)
    out["kem"] = {"mode": mode, "pairs": len(seeds), "seconds_all_pairs": kem_s}
    log(f"[crypto] pair seeds via {mode}: {kem_s:.2f}s for {len(seeds)} pairs")
    for d in d_list:
        rng = np.random.default_rng(0)
        com = ModuleSISCommitter(d)
        z = rng.integers(-127, 128, size=d).astype(np.int8)
        t = time.time(); com.commit(z, rng); t_commit = time.time() - t
        dd = min(d, 1_000_000) if quick else d
        msk = RLWEMasker(dd)
        xs = {k: rng.integers(-127, 128, size=dd) for k in range(bucket)}
        masked, s_sum = {}, np.zeros(N_MASK, np.int64)
        t_mask = None
        for k in range(bucket):
            t = time.time()
            sk, term = msk.term(rng)
            masked[k] = (mask(xs[k], k, K, seeds, 1) + term) % Q
            if t_mask is None:
                t_mask = time.time() - t
            s_sum = s_sum + np.where(sk > Q // 2, sk - Q, sk)
        t = time.time()
        tot, reveals = unmask_bucket(masked, list(range(bucket)), K, seeds, 1)
        rec = msk.decode(tot % Q, s_sum)
        t_unmask = time.time() - t
        correct = bool(np.array_equal(rec, sum(xs[k] for k in range(bucket))))
        scale = d / dd
        res = {"d": d, "m_polys": com.m, "commit_s": t_commit, "commit_bytes": com.bytes(),
               "mask_s_per_client": t_mask * scale, "bucket_unmask_decode_s": t_unmask * scale,
               "bucket_sum_exact": correct, "pair_seed_reveals": reveals,
               "payload_bytes": {"fp32": 4 * d, "int8": d, f"masked_zq_{COEFF_BITS}bit": d * COEFF_BITS / 8,
                                 "jl_sketch_64": 64 * 4},
               "host": "kaggle-cpu" if os.path.exists("/kaggle") else "local"}
        out["per_model"][str(d)] = res
        log(f"[crypto] d={d:,}: commit {t_commit:.2f}s ({com.bytes()/1024:.1f} KB), mask {t_mask * scale:.2f}s/client, "
            f"bucket unmask+decode {t_unmask * scale:.2f}s, exact={correct}")
    return out
