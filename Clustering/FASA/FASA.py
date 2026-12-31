"""FASA (Li and Paparrizos, SIGMOD 2026), following FASA of https://github.com/TheDatumOrg/MUFASA, in Numba.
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


@nb.njit
def zscore1(a):
    """scipy.stats.zscore(a, ddof=1) followed by nan_to_num: a constant series becomes all zeros"""
    n = a.shape[0]
    out = np.zeros(n)
    if n < 2:
        return out
    mean = 0.0
    for i in range(n):
        mean += a[i]
    mean /= n
    ss = 0.0
    for i in range(n):
        d = a[i] - mean
        ss += d * d
    std = math.sqrt(ss / (n - 1))
    if std > 0.0 and np.isfinite(std):
        for i in range(n):
            out[i] = (a[i] - mean) / std
    return out


@nb.njit
def roll_zeropad(a, shift):
    n = a.shape[0]
    if shift == 0:
        return a.copy()
    res = np.zeros(n)
    if abs(shift) > n:
        return res
    if shift < 0:
        s = -shift
        for i in range(n - s):
            res[i] = a[i + s]
    else:
        for i in range(n - shift):
            res[i + shift] = a[i]
    return res


@nb.njit
def fft_rows_pad(x, N):
    """offline: the FFT of every series, zero-padded to the next power of two N >= 2L-1 (the same padded complex vector and the same fft call as inside a pair)"""
    n, L = x.shape
    out = np.empty((n, N), dtype=np.complex128)
    for i in range(n):
        b = np.zeros(N, dtype=np.complex128)
        for t in range(L):
            b[t] = x[i, t]
        out[i] = np.fft.fft(b)
    return out


@nb.njit
def sq_norms(x):
    n, L = x.shape
    out = np.empty(n)
    for i in range(n):
        s = 0.0
        for t in range(L):
            s += x[i, t] * x[i, t]
        out[i] = s
    return out


@nb.njit
def ncc_argmax_spec(Fx, sx, Fy, sy, L, N):
    """max (and its index in the concatenated order cc[-(L-1):], cc[:L]) of the normalised cross-correlation, from the two padded spectra and the squared norms: one ifft per pair"""
    den = math.sqrt(sx) * math.sqrt(sy)
    if den < 1e-9:
        den = 1.7e308
    cc = np.fft.ifft(Fx * np.conj(Fy)).real
    best = -1.7e308
    best_c = 0
    for c in range(2 * L - 1):
        if c >= L - 1:
            pos = c - (L - 1)
        else:
            pos = N - (L - 1) + c
        v = cc[pos] / den
        if v > best:
            best = v
            best_c = c
    return best, best_c


@nb.njit
def sbd_shift_spec(Fc, sc, Fy, sy, y, N):
    L = y.shape[0]
    best, c = ncc_argmax_spec(Fc, sc, Fy, sy, L, N)
    return roll_zeropad(y, (c + 1) - L)


@nb.njit
def extract_shape(idx, x, Fx, sy, j, cur_center, Fc, sc, pick, N):
    m, L = x.shape
    cnt = 0
    for i in range(m):
        if idx[i] == j:
            cnt += 1
    if cnt == 0:
        return x[pick].copy()
    zero_center = True
    for t in range(L):
        if cur_center[t] != 0.0:
            zero_center = False
            break
    sum_cur = np.zeros(L)
    for i in range(m):
        if idx[i] == j:
            if zero_center:
                opt_x = x[i].copy()
            else:
                opt_x = sbd_shift_spec(Fc, sc, Fx[i], sy[i], x[i], N)
            b = zscore1(opt_x)
            mean = 0.0
            for t in range(L):
                mean += b[t]
            mean /= L
            for t in range(L):
                sum_cur[t] += b[t] - mean
    nrm = 0.0
    for t in range(L):
        nrm += sum_cur[t] * sum_cur[t]
    nrm = math.sqrt(nrm)
    centroid = np.zeros(L)
    if nrm > 0.0:
        for t in range(L):
            centroid[t] = sum_cur[t] / nrm
    return zscore1(centroid)


@nb.njit
def update_centroids(idx, x, Fx, sy, centroids, Fcent, scent, fallback_row, N):
    for j in range(centroids.shape[0]):
        centroids[j] = extract_shape(idx, x, Fx, sy, j, centroids[j], Fcent[j], scent[j], fallback_row[j], N)


@nb.njit
def assign(x, Fx, sy, centroids, Fcent, scent, distances, N):
    m, L = x.shape
    k = centroids.shape[0]
    for q in range(k):                                   # the padded spectra of the k centroids, once per iteration
        b = np.zeros(N, dtype=np.complex128)
        s = 0.0
        for t in range(L):
            b[t] = centroids[q, t]
            s += centroids[q, t] * centroids[q, t]
        Fcent[q] = np.fft.fft(b)
        scent[q] = s
    idx = np.empty(m, dtype=np.int64)
    for p in range(m):
        bq = 0
        bd = 1.7e308
        for q in range(k):
            best, c = ncc_argmax_spec(Fcent[q], scent[q], Fx[p], sy[p], L, N)
            d = 1.0 - best
            distances[p, q] = d
            if d < bd:
                bd = d
                bq = q
        idx[p] = bq
    return idx


def warmup(params):
    x = np.random.RandomState(0).randn(6, 12)
    N = 32
    idx = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    cen = np.zeros((2, 12))
    fb = np.zeros((2,), dtype=np.int64)
    Fx = fft_rows_pad(x, N)
    sy = sq_norms(x)
    Fc = np.zeros((2, N), dtype=np.complex128)
    sc = np.zeros(2)
    update_centroids(idx, x, Fx, sy, cen, Fc, sc, fb, N)
    assign(x, Fx, sy, cen, Fc, sc, np.empty((6, 2)), N)
    update_centroids(idx, x, Fx, sy, cen, Fc, sc, fb, N)
    assign(x, Fx, sy, cen, Fc, sc, np.empty((6, 2)), N)


def FASA(x, k, init_idx, fallback, tm, max_iter=100):
    m, L = x.shape
    N = 1 << (2 * L - 1).bit_length()
    t0 = time.time()                                     # ---- offline: the padded FFT of every series and the squared norms
    Fx = fft_rows_pad(x, N)
    sy = sq_norms(x)
    tm[3] = time.time() - t0
    idx = init_idx.copy()
    centroids = np.zeros((k, L))
    Fcent = np.zeros((k, N), dtype=np.complex128)
    scent = np.zeros(k)
    distances = np.empty((m, k))
    tm[4] = float(x.nbytes + Fx.nbytes + sy.nbytes)                                   # stored: the series, their padded spectra and squared norms (the k centroid structures are small)
    for it in range(max_iter):
        old_idx = idx
        t0 = time.time()
        update_centroids(idx, x, Fx, sy, centroids, Fcent, scent, fallback[it], N)
        t1 = time.time()
        idx = assign(x, Fx, sy, centroids, Fcent, scent, distances, N)
        t2 = time.time()
        tm[0] += t1 - t0
        tm[1] += t2 - t1
        tm[2] += 1
        if np.array_equal(old_idx, idx):
            break
    return idx


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    tm = [0.0, 0.0, 0, 0.0, 0.0]
    start_time = time.time()
    idx = FASA(x, k, init_idx, fallback, tm)
    end_time = time.time()
    m, L = x.shape
    return {"labels": idx, "runtime_s": end_time - start_time, "offline_s": tm[3],
            "breakdown": {"centroid_update_s": tm[0], "assignment_s": tm[1]},
            "extras": {"iterations": int(tm[2]), "fft_size": 1 << (2 * x.shape[1] - 1).bit_length(),
                       "stored_bytes": int(tm[4]), "raw_bytes": int(x.nbytes)}}
