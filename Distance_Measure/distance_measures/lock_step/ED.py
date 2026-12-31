"""Euclidean distance (ED).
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
def ed_nn(Xq, Xr, nn_index):
    nq, L = Xq.shape
    nr = Xr.shape[0]
    for i in range(nq):
        best = 1.7e308
        best_j = 0
        for j in range(nr):
            s = 0.0
            for k in range(L):
                d = Xq[i, k] - Xr[j, k]
                s += d * d
            s = math.sqrt(s)
            if s < best:
                best = s
                best_j = j
        nn_index[i] = best_j


def warmup(params):
    x = np.random.RandomState(0).randn(4, 16)
    ed_nn(x, x, np.empty(4, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    nn_index = np.empty(Xte.shape[0], dtype=np.int64)
    t0 = time.time()
    ed_nn(Xte, Xtr, nn_index)
    online = time.time() - t0
    return {"nn_index": nn_index, "offline_s": 0.0, "online_s": online, "breakdown": {"pairwise_s": online},
            "extras": {"stored_bytes": int(Xtr.nbytes), "raw_bytes": int(Xtr.nbytes)}}
