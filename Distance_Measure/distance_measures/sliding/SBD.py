"""SBD, the shape-based distance (Paparrizos and Gravano, 2015): maximum normalized cross-correlation over all shifts, computed with
the FFT and inverse FFT, zero-padded to the next power of two >= 2L-1.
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


def next_pow2_fft_size(length):
    """Smallest power of two >= 2*length-1: zero-padding length that avoids circular wrap-around in the cross-correlation."""
    n = 1
    while n < 2 * length - 1:
        n <<= 1
    return n


@nb.njit
def fft_rows(X, N):
    n = X.shape[0]
    out = np.empty((n, N), dtype=np.complex128)
    for i in range(n):
        out[i] = np.fft.fft(X[i].astype(np.complex128), N)
    return out


@nb.njit
def row_norms(X):
    n, L = X.shape
    out = np.empty(n)
    for i in range(n):
        s = 0.0
        for k in range(L):
            s += X[i, k] * X[i, k]
        out[i] = math.sqrt(s)
    return out


@nb.njit
def sbd_nn(Fq, nq, Fr, nr, L, N, nn_index):
    lag_hi = N - (L - 1)
    for i in range(Fq.shape[0]):
        best = -1.7e308
        best_j = 0
        for j in range(Fr.shape[0]):
            cc = np.fft.ifft(Fq[i] * np.conj(Fr[j])).real
            m = cc[0]
            for k in range(1, L):
                if cc[k] > m:
                    m = cc[k]
            for k in range(lag_hi, N):
                if cc[k] > m:
                    m = cc[k]
            den = nq[i] * nr[j]
            s = m / den if den >= 1e-9 else 0.0
            if s > best:
                best = s
                best_j = j
        nn_index[i] = best_j


def warmup(params):
    x = np.random.RandomState(0).randn(4, 12)
    N = next_pow2_fft_size(12)
    F = fft_rows(x, N)
    n = row_norms(x)
    sbd_nn(F, n, F, n, 12, N, np.empty(4, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    ntr, L = Xtr.shape
    nte = Xte.shape[0]
    N = next_pow2_fft_size(L)

    t0 = time.time()                       # ---- offline: FFT only
    Ftr = fft_rows(Xtr, N)
    Fte = fft_rows(Xte, N)
    offline = time.time() - t0

    t0 = time.time()                       # ---- online
    ntr_norm = row_norms(Xtr)
    nte_norm = row_norms(Xte)
    t_prep = time.time() - t0
    nn_index = np.empty(nte, dtype=np.int64)
    t1 = time.time()
    sbd_nn(Fte, nte_norm, Ftr, ntr_norm, L, N, nn_index)
    t_pair = time.time() - t1
    online = time.time() - t0

    return {"nn_index": nn_index, "offline_s": offline, "online_s": online,
            "breakdown": {"norms_s": t_prep, "pairwise_s": t_pair}, "extras": {"fft_size": N, "stored_bytes": int(Ftr.nbytes + ntr_norm.nbytes), "raw_bytes": int(Xtr.nbytes)}}
