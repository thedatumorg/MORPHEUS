"""FCM: fuzzy C-means on cepstral coefficients (Maharaj and D'Urso, 2011), m = 2, stop when the largest membership change is below 1e-5.
The number of cepstral coefficients is p = ceil(sqrt(L)), the minimum the paper suggests in Sec. 4.4; a positive "p" sets a fixed
number instead. Options "np" and "lnp" select the normalized and log normalized periodogram.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import math
import time

import numpy as np

import frequency_utils as fu

MAX_ITER_FCM = 10000
TAU = 1e-5


def make_features(x, params):
    if params["feature"] == "cp":
        T = x.shape[1]
        p = int(params["p"]) if int(params["p"]) > 0 else math.ceil(math.sqrt(T))
        return fu.cp_features(x, p)
    return fu.np_features(x, 1 if params["feature"] == "lnp" else 0)


def warmup(params):
    x = np.random.RandomState(0).randn(8, 24)
    F = make_features(x, params)
    U0 = np.full((8, 2), 0.5)
    fu.fcm(F, 2, float(params["m"]), U0, TAU, MAX_ITER_FCM)


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    m = float(params["m"])
    n = x.shape[0]
    U0 = np.full((n, k), (1.0 - math.sqrt(2.0) / 2.0) / k)          # Sec. 3.1.4: (1 - sqrt(2)/2) U_uniform + sqrt(2)/2 U_random-crisp
    U0[np.arange(n), init_idx] += math.sqrt(2.0) / 2.0
    start_time = time.time()
    t0 = time.time()
    F = make_features(x, params)                                # offline: the spectral transform
    offline = time.time() - t0
    t1 = time.time()
    U, iters, cent = fu.fcm(F, k, m, U0, TAU, MAX_ITER_FCM)
    t_fcm = time.time() - t1
    end_time = time.time()
    labels = np.argmax(U, axis=1)
    K = F.shape[1]
    return {"labels": labels.astype(np.int64), "runtime_s": end_time - start_time, "offline_s": offline,
            "breakdown": {"fcm_s": t_fcm},
            "extras": {"iterations": int(iters), "hit_iteration_cap": bool(iters >= MAX_ITER_FCM), "K": int(K), "n_bins": int(K),
                       "stored_bytes": int(F.nbytes), "raw_bytes": int(x.nbytes)}}
