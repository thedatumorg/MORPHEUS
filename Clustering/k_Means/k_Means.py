"""k-Means with the Euclidean distance, following multidim_kMeans of https://github.com/TheDatumOrg/MUFASA, in Numba.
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


@nb.njit
def update_centroids(mem, X, cent):
    n, m = X.shape
    for k in range(cent.shape[0]):
        cnt = 0
        for t in range(m):
            cent[k, t] = 0.0
        for i in range(n):
            if mem[i] == k:
                cnt += 1
                for t in range(m):
                    cent[k, t] += X[i, t]
        if cnt > 0:
            for t in range(m):
                cent[k, t] /= cnt


@nb.njit
def assign(X, cent, Dist):
    n, m = X.shape
    mem = np.empty(n, dtype=np.int64)
    for i in range(n):
        bk = 0
        bd = 1.7e308
        for k in range(cent.shape[0]):
            s = 0.0
            for t in range(m):
                d = X[i, t] - cent[k, t]
                s += d * d
            dist = math.sqrt(s)
            Dist[i, k] = dist
            if dist < bd:
                bd = dist
                bk = k
        mem[i] = bk
    return mem


@nb.njit
def diff_norm(a, b):
    s = 0.0
    for i in range(a.shape[0]):
        d = a[i] - b[i]
        s += d * d
    return math.sqrt(s)


@nb.njit
def sum_sq_error(Dist, mem):
    s = 0.0
    for i in range(mem.shape[0]):
        s += Dist[i, mem[i]]
    return s


def warmup(params):
    """compile every argument-type combination of the real run (float memberships in the first iteration, integer ones afterwards)"""
    X = np.random.RandomState(0).randn(8, 10)
    cent = np.zeros((2, 10))
    Dist = np.zeros((8, 2))
    mem_f = (np.arange(8) % 2).astype(np.float64)
    update_centroids(mem_f, X, cent)
    mem = assign(X, cent, Dist)
    update_centroids(mem, X, cent)
    diff_norm(mem_f, mem.astype(np.float64))
    diff_norm(mem, mem.astype(np.float64))
    sum_sq_error(Dist, mem)


def multidim_kMeans(X, K, mem, tm):
    n, m = X.shape
    Dist = np.zeros((n, K))
    cent = np.zeros((K, m))
    prevErr = -1
    try_ = 0
    for iter in range(100):
        prev_mem = mem.copy()
        t0 = time.time()
        update_centroids(mem, X, cent)
        t1 = time.time()
        mem = assign(X, cent, Dist)
        t2 = time.time()
        tm[0] += t1 - t0
        tm[1] += t2 - t1
        tm[2] += 1
        err_ = diff_norm(prev_mem, mem.astype(np.float64))
        if err_ == 0:
            break
        else:
            if err_ == prevErr:
                try_ += 1
                if try_ > 2:
                    break
            else:
                prevErr = err_
                try_ = 0
    finalNorm = diff_norm(prev_mem, mem.astype(np.float64))
    sqe = sum_sq_error(Dist, mem)
    return mem, cent, finalNorm, sqe


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    tm = [0.0, 0.0, 0]
    mem0 = init_idx.astype(np.float64)                   # float memberships at the start
    start_time = time.time()
    predictions, cent, finalNorm, sqe = multidim_kMeans(x, k, mem0, tm)
    end_time = time.time()
    return {"labels": predictions, "runtime_s": end_time - start_time,
            "breakdown": {"centroid_update_s": tm[0], "assignment_s": tm[1]},
            "extras": {"iterations": int(tm[2]), "final_norm": float(finalNorm), "sse": float(sqe),
                       "stored_bytes": int(x.nbytes), "raw_bytes": int(x.nbytes)}}
