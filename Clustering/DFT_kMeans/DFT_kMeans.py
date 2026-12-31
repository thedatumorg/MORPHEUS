"""DFT k-Means (Beringer and Hullermeier, 2006): k-Means on the first DFT coefficients. The number of coefficients is the median number
of bins that hold the energy ratio (default 0.99) of a series; at most 100 iterations. The series are zero-padded to 2L-1.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import math
import time

import numba as nb
import numpy as np
import rocket_fft  # noqa: F401  registers numba-compatible numpy.fft

from k_Means.k_Means import update_centroids, assign, warmup as _km_warmup

MAX_ITER = 100


@nb.njit
def dft_bins(X, N, B):
    """the DFT bins 1..B of every row, zero-padded to length N, complex n x B"""
    n = X.shape[0]
    out = np.empty((n, B), dtype=np.complex128)
    for i in range(n):
        F = np.fft.fft(X[i].astype(np.complex128), N)
        for k in range(B):
            out[i, k] = F[k + 1]
    return out


@nb.njit
def energy_m_min(F, energy):
    """number of retained coefficients (energy rule): per series the smallest number of bins that hold `energy` of its energy, then the ceiling of the median over the series"""
    n, B = F.shape
    ks = np.empty(n, dtype=np.int64)
    for i in range(n):
        tot = 0.0
        for k in range(B):
            tot += F[i, k].real * F[i, k].real + F[i, k].imag * F[i, k].imag
        if tot > 0.0:
            thr = energy * tot
            c = 0.0
            cnt = 0
            for k in range(B):
                c += F[i, k].real * F[i, k].real + F[i, k].imag * F[i, k].imag
                if c < thr:
                    cnt += 1
                else:
                    break
            ks[i] = cnt + 1
        else:
            ks[i] = B
    cnt_hist = np.zeros(B + 2, dtype=np.int64)         # median of the integers ks in 1..B+1 from a histogram: O(N + B) time, no sorting
    for i in range(n):
        cnt_hist[ks[i]] += 1
    lo = (n - 1) // 2
    hi = n // 2
    c_cnt = 0
    v_lo = -1
    v_hi = -1
    for v in range(B + 2):
        c_cnt += cnt_hist[v]
        if v_lo < 0 and c_cnt > lo:
            v_lo = v
        if c_cnt > hi:
            v_hi = v
            break
    m = int(math.ceil(0.5 * (v_lo + v_hi)))
    return min(max(m, 1), B)


@nb.njit
def stack_features(F, m):
    n = F.shape[0]
    out = np.empty((n, 2 * m))
    for i in range(n):
        for k in range(m):
            out[i, 2 * k] = F[i, k].real
            out[i, 2 * k + 1] = F[i, k].imag
    return out


def warmup(params):
    _km_warmup(params)
    x = np.random.RandomState(0).randn(8, 24)
    N = 2 * x.shape[1] - 1
    F = dft_bins(x, N, (N - 1) // 2)
    stack_features(F, energy_m_min(F, float(params["energy"])))


def lloyd(F, k, init_idx, tm):
    """the paper's K-means loop: assign every series to the closest centre, replace every centre by the mean of its cluster, until no assignment changes"""
    n, m = F.shape
    Dist = np.zeros((n, k))
    cent = np.zeros((k, m))
    mem = init_idx.astype(np.float64)
    changed = True
    it = 0
    while changed and it < MAX_ITER:
        t0 = time.time()
        update_centroids(mem, F, cent)
        t1 = time.time()
        new = assign(F, cent, Dist)
        t2 = time.time()
        tm[0] += t1 - t0
        tm[1] += t2 - t1
        changed = not np.array_equal(mem.astype(np.int64), new)
        mem = new
        it += 1
    return mem, it, changed


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    energy = float(params["energy"])
    start_time = time.time()
    t0 = time.time()
    N = 2 * x.shape[1] - 1                                     # zero-padding to 2L-1
    B = (N - 1) // 2
    full = dft_bins(x, N, B)                                   # offline: the DFT, bins 1..B
    offline = time.time() - t0
    m = energy_m_min(full, energy)                             # online: energy rule, then the first m bins are the features
    F = stack_features(full, m)
    del full
    tm = [0.0, 0.0]
    pred, iters, hit_cap = lloyd(F, k, init_idx, tm)
    end_time = time.time()
    m = F.shape[1]                                             # 2 * (number of kept bins)
    return {"labels": np.asarray(pred, dtype=np.int64), "runtime_s": end_time - start_time, "offline_s": offline,
            "breakdown": {"centroid_update_s": tm[0], "assignment_s": tm[1]},
            "extras": {"iterations": int(iters), "hit_iteration_cap": bool(hit_cap), "K": int(m // 2), "n_bins": int(B), "fft_size": int(N),
                       "stored_bytes": int(F.nbytes), "raw_bytes": int(x.nbytes)}}
