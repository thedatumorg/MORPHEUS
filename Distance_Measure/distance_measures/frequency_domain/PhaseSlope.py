"""Phase slope (cf. Nolte et al., 2008): the delay of a pair is estimated from the slope of the phase of the cross-spectrum (argument
of its lag-one autocorrelation), and the series are compared coherently at that delay. Zero-padding to 2L-1, all positive-frequency
bins, no parameter.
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
def pair_similarity(qr, qi, eq, rr, ri, er):
    K = qr.shape[0]
    # ---- pass 1: slope of the phase of the cross-spectrum = argument of its complex lag-one autocorrelation
    ar = 0.0
    ai = 0.0
    zr_prev = qr[0] * rr[0] + qi[0] * ri[0]
    zi_prev = qi[0] * rr[0] - qr[0] * ri[0]
    for k in range(K - 1):
        zr = qr[k + 1] * rr[k + 1] + qi[k + 1] * ri[k + 1]
        zi = qi[k + 1] * rr[k + 1] - qr[k + 1] * ri[k + 1]
        ar += zr * zr_prev + zi * zi_prev                   # Re( Z_{k+1} conj(Z_k) )
        ai += zi * zr_prev - zr * zi_prev                   # Im( Z_{k+1} conj(Z_k) )
        zr_prev = zr
        zi_prev = zi
    s = math.atan2(ai, ar)
    # ---- pass 2: coherent sum at the estimated delay, sum_k Re(Z_k exp(-i k s)) = sum_k (Re Z_k cos(k s) + Im Z_k sin(k s)), bin k is stored at index k-1; cos and sin evaluated for every bin
    coh = 0.0
    for k in range(K):
        zr = qr[k] * rr[k] + qi[k] * ri[k]
        zi = qi[k] * rr[k] - qr[k] * ri[k]
        a = (k + 1) * s
        coh += zr * math.cos(a) + zi * math.sin(a)
    return coh / (math.sqrt(eq * er) + 1e-12)


@nb.njit
def nn_search(qr, qi, qe, rr, ri, re, nn_index):
    for i in range(qr.shape[0]):
        best = -1.7e308
        best_j = 0
        for j in range(rr.shape[0]):
            v = pair_similarity(qr[i], qi[i], qe[i], rr[j], ri[j], re[j])
            if v > best:
                best = v
                best_j = j
        nn_index[i] = best_j


def warmup(params):
    x = np.random.RandomState(0).randn(6, 24)
    N = 2 * 24 - 1
    B = n_bins(N)
    F = fft_rows(x, N)
    K = B
    a, b, e = complex_features(F, K)
    nn_search(a, b, e, a, b, e, np.empty(6, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    L = Xtr.shape[1]
    N = 2 * L - 1                          # zero-padding to 2L-1: the smallest alias-free size for the cross-correlation (a power of two only helps an IFFT, which this method never runs)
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
