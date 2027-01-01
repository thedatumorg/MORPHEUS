"""PER-HC: hierarchical clustering with complete linkage (cut at k clusters) on the PER periodogram distance, following the
TSclust workflow hclust(diss(...)) and cutree(k). Deterministic.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

import frequency_utils as fu


def warmup(params):
    P = fu.periodograms(np.random.RandomState(0).randn(8, 24), fu.nextn(24), fu.TAPER)
    linkage(fu.per_condensed(P), method="complete")


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    n, L = x.shape
    start_time = time.time()
    t0 = time.time()
    Np = fu.nextn(L)
    P = fu.periodograms(x, Np, fu.TAPER)
    offline = time.time() - t0                                   # offline: the spectral transform
    t1 = time.time()
    cond = fu.per_condensed(P)
    t_dm = time.time() - t1
    t2 = time.time()
    Z = linkage(cond, method="complete")                         # R's hclust default (the documented TSclust workflow: hclust(diss(...)))
    labels = fcluster(Z, k, criterion="maxclust") - 1            # cutree(hc, k)
    t_hc = time.time() - t2
    end_time = time.time()
    return {"labels": labels.astype(np.int64), "runtime_s": end_time - start_time, "offline_s": offline,
            "breakdown": {"distance_matrix_s": t_dm, "linkage_s": t_hc},
            "extras": {"iterations": 1, "fft_size": int(Np), "n_bins": int(P.shape[1]),
                       "stored_bytes": int(P.nbytes), "matrix_bytes": int(cond.nbytes), "raw_bytes": int(x.nbytes)}}   # the distance matrix is not storage
