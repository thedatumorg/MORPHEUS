"""PER, the periodogram distance of Caiado et al. (2006), ported from diss.PER of the R package TSclust with its defaults
(linear detrending, 10% split-cosine taper, padding to nextn(L)). Euclidean distance between periodograms.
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

TAPER = 0.1                                           # spec.pgram default


def nextn(n):
    """R's nextn(n, factors = c(2, 3, 5)): smallest integer >= n that factors into 2, 3 and 5"""
    m = n
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


@nb.njit
def periodograms(X, Np, taper):
    """spec.pgram(x, plot = FALSE)$spec for every row of X (defaults: detrend = TRUE, taper, fast padding to Np, no kernel); returns the floor(Np/2) positive-frequency values"""
    n, L = X.shape
    Nspec = Np // 2
    out = np.empty((n, Nspec))
    m = int(math.floor(L * taper))
    w = np.empty(m)
    for j in range(m):                                # spec.taper: 0.5 * (1 - cos(pi * (2j - 1) / (2m))), j = 1..m
        w[j] = 0.5 * (1.0 - math.cos(math.pi * (2 * (j + 1) - 1) / (2.0 * m)))
    u2 = 1.0 - (5.0 / 8.0) * taper * 2.0
    sumt2 = L * (float(L) * L - 1.0) / 12.0
    buf = np.zeros(Np, dtype=np.complex128)
    for i in range(n):
        mean = 0.0
        for t in range(L):
            mean += X[i, t]
        mean /= L
        st = 0.0
        for t in range(L):
            st += X[i, t] * ((t + 1) - (L + 1) / 2.0)
        for t in range(Np):
            buf[t] = 0.0
        for t in range(L):
            v = X[i, t] - mean - st * ((t + 1) - (L + 1) / 2.0) / sumt2
            if t < m:
                v *= w[t]
            elif t >= L - m:
                v *= w[L - 1 - t]
            buf[t] = v
        F = np.fft.fft(buf)
        for k in range(Nspec):
            re = F[k + 1].real
            im = F[k + 1].imag
            out[i, k] = (re * re + im * im) / (L * 1.0) / u2
    return out


@nb.njit(inline="always")
def pair_distance_sq(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        d = a[k] - b[k]
        s += d * d
    return s


@nb.njit
def nn_search(Q, R, nn_index):
    for i in range(Q.shape[0]):
        best = 1.7e308
        best_j = 0
        for j in range(R.shape[0]):
            d = pair_distance_sq(Q[i], R[j])
            if d < best:
                best = d
                best_j = j
        nn_index[i] = best_j


def warmup(params):
    x = np.random.RandomState(0).randn(6, 24)
    P = periodograms(x, nextn(24), TAPER)
    nn_search(P, P, np.empty(6, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    L = Xtr.shape[1]
    Np = nextn(L)

    t0 = time.time()                       # ---- offline: spectral transform (detrend, taper, pad, FFT, periodogram)
    Ptr = periodograms(Xtr, Np, TAPER)
    Pte = periodograms(Xte, Np, TAPER)
    offline = time.time() - t0

    t0 = time.time()                       # ---- online: pairwise distances
    nn_index = np.empty(Xte.shape[0], dtype=np.int64)
    nn_search(Pte, Ptr, nn_index)
    online = time.time() - t0

    return {"nn_index": nn_index, "offline_s": offline, "online_s": online,
            "breakdown": {"k_selection_s": 0.0, "features_s": 0.0, "pairwise_s": online},
            "extras": {"K": int(Ptr.shape[1]), "n_bins": int(Ptr.shape[1]), "fft_size": int(Np),
                       "stored_bytes": int(Ptr.nbytes), "raw_bytes": int(Xtr.nbytes)}}
