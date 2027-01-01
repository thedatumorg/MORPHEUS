"""k-Shape (Paparrizos and Gravano, 2015), following the implementation of https://github.com/TheDatumOrg/MUFASA, in Numba.
The shape extraction computes only the top eigenvector (Lanczos, scipy eigsh) of the doubly centered matrix.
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
from scipy.sparse.linalg import eigsh, ArpackNoConvergence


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
def prep_cluster(idx, x, Fx, sy, j, cur_center, Fc, sc, N):
    """alignment + z-score of the members of cluster j, then S = Y'Y and its double centering M = P S P, P = I - 11'/L, computed in O(L^2).
    Returns the aligned members a and M."""
    m, L = x.shape
    cnt = 0
    for i in range(m):
        if idx[i] == j:
            cnt += 1
    zero_center = True
    for t in range(L):
        if cur_center[t] != 0.0:
            zero_center = False
            break
    a = np.empty((cnt, L))
    y = np.empty((cnt, L))
    r = 0
    for i in range(m):
        if idx[i] == j:
            if zero_center:
                opt_x = x[i].copy()
            else:
                opt_x = sbd_shift_spec(Fc, sc, Fx[i], sy[i], x[i], N)
            a[r] = opt_x
            y[r] = zscore1(opt_x)
            r += 1
    s = np.dot(y.T, y)
    rm = np.empty(L)
    g = 0.0
    for i in range(L):
        t = 0.0
        for k in range(L):
            t += s[i, k]
        rm[i] = t / L
        g += rm[i]
    g /= L
    for i in range(L):
        for k in range(L):
            s[i, k] = s[i, k] - rm[i] - rm[k] + g
    return a, s


@nb.njit
def fix_sign(a, centroid):
    d1 = 0.0
    d2 = 0.0
    for r in range(a.shape[0]):
        s1 = 0.0
        s2 = 0.0
        for t in range(a.shape[1]):
            s1 += (a[r, t] - centroid[t]) ** 2
            s2 += (a[r, t] + centroid[t]) ** 2
        d1 += math.sqrt(s1)
        d2 += math.sqrt(s2)
    if d1 >= d2:
        centroid = -centroid
    return zscore1(centroid)


@nb.njit
def count_members(idx, j):
    c = 0
    for i in range(idx.shape[0]):
        if idx[i] == j:
            c += 1
    return c


STATS = {"eigsh_fallbacks": 0}


def top_eigvec(M):
    """eigenvector of the largest eigenvalue of the symmetric M (ARPACK Lanczos, fixed start vector so that a run does not depend on earlier calls; M has zero row sums, so the constant vector would be a bad start); the full eigh only if ARPACK does not converge"""
    L = M.shape[0]
    if L < 4:
        return np.linalg.eigh(M)[1][:, L - 1].copy()
    try:
        return eigsh(M, k=1, which="LA", v0=np.random.RandomState(0).standard_normal(L))[1][:, 0].copy()
    except ArpackNoConvergence:
        STATS["eigsh_fallbacks"] += 1
        return np.linalg.eigh(M)[1][:, L - 1].copy()


def update_centroids(idx, x, Fx, sy, centroids, Fcent, scent, fallback_row, N):
    for j in range(centroids.shape[0]):
        if count_members(idx, j) == 0:
            centroids[j] = x[fallback_row[j]].copy()
            continue
        a, M = prep_cluster(idx, x, Fx, sy, j, centroids[j], Fcent[j], scent[j], N)
        centroids[j] = fix_sign(a, top_eigvec(M))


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


def kshape(x, k, init_idx, fallback, tm, max_iter=100):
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
    STATS["eigsh_fallbacks"] = 0
    start_time = time.time()
    idx = kshape(x, k, init_idx, fallback, tm)
    end_time = time.time()
    m, L = x.shape
    return {"labels": idx, "runtime_s": end_time - start_time, "offline_s": tm[3],
            "breakdown": {"centroid_update_s": tm[0], "assignment_s": tm[1]},
            "extras": {"iterations": int(tm[2]), "fft_size": 1 << (2 * x.shape[1] - 1).bit_length(),
                       "eigsh_fallbacks": int(STATS["eigsh_fallbacks"]), "stored_bytes": int(tm[4]), "matrix_bytes": int(8 * L * L)}}   # the L x L eigen matrix is working memory, not storage
