"""Shared offline stage of TROUT and the phase slope: FFT and the real / imaginary parts of all positive-frequency bins.
No truncation is applied to these baselines.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import math

import numba as nb
import numpy as np
import rocket_fft  # noqa: F401  registers numba-compatible numpy.fft


def n_bins(N):
    """positive-frequency bins 1..B of a real series without the Nyquist bin: B = N/2 - 1 for even N, (N-1)/2 for odd N"""
    return (N - 1) // 2


@nb.njit
def fft_rows(X, N):
    """FFT of every row, zero-padded to length N (numpy.fft.fft of rocket-fft, the same call as in SBD_Numba.py)"""
    n = X.shape[0]
    out = np.empty((n, N), dtype=np.complex128)
    for i in range(n):
        out[i] = np.fft.fft(X[i].astype(np.complex128), N)
    return out


@nb.njit
def complex_features(F, K):
    """real and imaginary part of bins 1..K and the energy over the K bins"""
    n = F.shape[0]
    xr = np.empty((n, K))
    xi = np.empty((n, K))
    en = np.empty(n)
    for i in range(n):
        e = 0.0
        for k in range(K):
            re = F[i, k + 1].real
            im = F[i, k + 1].imag
            xr[i, k] = re
            xi[i, k] = im
            e += re * re + im * im
        en[i] = e
    return xr, xi, en
