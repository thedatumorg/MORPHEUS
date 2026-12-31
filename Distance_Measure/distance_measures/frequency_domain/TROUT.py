"""TROUT distance (Weylandt and Michailidis, ICASSP 2021): Euclidean distance between the Fourier coefficients after the best single
phase rotation, d^2 = ||x||^2 + ||y||^2 - 2 |<x, y>|. Whole-series DFT of length L, all positive-frequency bins, no parameter.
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

from .spectral_utils import n_bins, fft_rows, complex_features


@nb.njit(inline="always")
def pair_distance_sq(qr, qi, eq, rr, ri, er):
    pr = 0.0
    pi_ = 0.0
    for k in range(qr.shape[0]):
        pr += qr[k] * rr[k] + qi[k] * ri[k]                 # real part of conj(q_k) r_k
        pi_ += qr[k] * ri[k] - qi[k] * rr[k]                # imaginary part
    return eq + er - 2.0 * math.sqrt(pr * pr + pi_ * pi_)


@nb.njit
def nn_search(qr, qi, qe, rr, ri, re, nn_index):
    for i in range(qr.shape[0]):
        best = 1.7e308
        best_j = 0
        for j in range(rr.shape[0]):
            d = pair_distance_sq(qr[i], qi[i], qe[i], rr[j], ri[j], re[j])
            if d < best:
                best = d
                best_j = j
        nn_index[i] = best_j


def warmup(params):
    x = np.random.RandomState(0).randn(6, 24)
    N = 24
    B = n_bins(N)
    F = fft_rows(x, N)
    K = B
    a, b, e = complex_features(F, K)
    nn_search(a, b, e, a, b, e, np.empty(6, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    L = Xtr.shape[1]
    N = L                                  # whole-sample DFT of the series: no zero-padding, no taper, no smoothing (the paper's setting)
    B = n_bins(N)

    t0 = time.time()                       # ---- offline: FFT only
    Ftr = fft_rows(Xtr, N)
    Fte = fft_rows(Xte, N)
    offline = time.time() - t0

    t0 = time.time()                       # ---- online
    K = B                                  # all bins 1..B, as in the original method (no truncation, no parameter)
    t_ksel = 0.0
    t1 = time.time()
    rr, ri, re = complex_features(Ftr, K)
    qr, qi, qe = complex_features(Fte, K)
    t_feat = time.time() - t1
    nn_index = np.empty(Xte.shape[0], dtype=np.int64)
    t2 = time.time()
    nn_search(qr, qi, qe, rr, ri, re, nn_index)
    t_pair = time.time() - t2
    online = time.time() - t0

    return {"nn_index": nn_index, "offline_s": offline, "online_s": online,
            "breakdown": {"k_selection_s": t_ksel, "features_s": t_feat, "pairwise_s": t_pair},
            "extras": {"K": int(K), "n_bins": int(B), "fft_size": int(N),
                       "stored_bytes": int(rr.nbytes + ri.nbytes + re.nbytes), "raw_bytes": int(Xtr.nbytes)}}
