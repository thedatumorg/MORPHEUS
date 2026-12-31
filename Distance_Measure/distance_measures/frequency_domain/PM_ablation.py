"""Ablation of the truncation rule: PM + M_auto (the automatic cut alone) and PM + M_min (the energy rule alone).
Everything except the number of retained bins is identical to PM.py (the same batched offline stage; only the final choice of the number of bins differs).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import time

import numba as nb
import numpy as np
import rocket_fft  # noqa: F401  registers numba-compatible numpy.fft

from .PM import (fft_size, n_bins, features, nn_search, accumulate_spectra, select_k_stats, energy_first, timed_fft, new_timers, batch_rows,
                 test_features)


@nb.njit
def accumulate_power(F, B, S):
    """Adds the power of every bin 1..B of the series in F (one batch) to the running sum S (the automatic cut needs no energy rule)."""
    for i in range(F.shape[0]):
        for k in range(B):
            re = F[i, k + 1].real
            im = F[i, k + 1].imag
            S[k] += re * re + im * im


def _accumulate(rule, F, B, energy, S, k_energy, row0):
    if rule == "auto":
        accumulate_power(F, B, S)
    else:
        accumulate_spectra(F, B, energy, S, k_energy, row0)


def _rule_k(rule, k_auto, k_min, B):
    """K = K_auto only or K_min only, kept in [2, B]"""
    K = k_auto if rule == "auto" else k_min
    return min(B, max(2, int(K)))


def _train_features(X, N, B, energy, t, rule):
    """Offline stage of PM (identical to PM.train_features) on the training series, with the retained bins K chosen by `rule` ("auto": K_auto alone, "min": K_min alone): the FFT one batch of series at a time (the spectra of all series never exist together), the automatic truncation K and the features on bins 1..K.
    One FFT per series: each batch adds to the running statistics of the truncation and caches its first `cap` bins, `cap` being a guess of K from the first batch (K itself if the first
    batch holds every series). The result does not depend on the batch size; only if the final K exceeds `cap` are the FFTs computed once more.
    Returns (K, K_auto, K_min, (magnitude, phase, energy))."""
    n = X.shape[0]
    rows = batch_rows(n, N)
    S = np.zeros(B)
    k_energy = np.zeros(n, dtype=np.int64)
    if rows >= n:                          # every spectrum fits in one batch
        F = timed_fft(X, N, t)
        t1 = time.time()
        _accumulate(rule, F, B, float(energy), S, k_energy, 0)
        K, k_auto, k_min = select_k_stats(S, k_energy, n, B)
        K = _rule_k(rule, k_auto, k_min, B)
        t["ksel"] += time.time() - t1
        t1 = time.time()
        feats = features(F, K)
        t["feat"] += time.time() - t1
        return K, k_auto, k_min, feats
    chunks = []                            # magnitudes and phases of the first `cap` bins, one pair per batch
    cap = 0
    for r0 in range(0, n, rows):
        F = timed_fft(X[r0:r0 + rows], N, t)
        t1 = time.time()
        _accumulate(rule, F, B, float(energy), S, k_energy, r0)
        if cap == 0:
            nb_ = F.shape[0]
            m_first = select_k_stats(S.copy(), k_energy[:nb_].copy(), nb_, B)[0]
            cap = min(B, 2 * m_first + 1)
        t["ksel"] += time.time() - t1
        t1 = time.time()
        m_, p_, _ = features(F, cap)
        chunks.append((m_, p_))
        t["feat"] += time.time() - t1
        del F
    t1 = time.time()
    K, k_auto, k_min = select_k_stats(S, k_energy, n, B)
    K = _rule_k(rule, k_auto, k_min, B)
    t["ksel"] += time.time() - t1
    t1 = time.time()
    if K <= cap:
        mag = np.empty((n, K))
        ph = np.empty((n, K))
        en = np.empty(n)
        r0 = 0
        for ci in range(len(chunks)):      # copy the first K bins, releasing every batch right after it is copied: the cache is never copied whole
            m_, p_ = chunks[ci]
            chunks[ci] = None
            b = m_.shape[0]
            mag[r0:r0 + b] = m_[:, :K]
            ph[r0:r0 + b] = p_[:, :K]
            en[r0:r0 + b] = energy_first(mag[r0:r0 + b], K)
            r0 += b
            del m_, p_
        t["feat"] += time.time() - t1
        return K, k_auto, k_min, (mag, ph, en)
    chunks = None                          # drop the cache before the second pass
    t["feat"] += time.time() - t1                 # K above the guess: compute the FFTs once more
    mag = np.empty((n, K))
    ph = np.empty((n, K))
    en = np.empty(n)
    for r0 in range(0, n, rows):
        F = timed_fft(X[r0:r0 + rows], N, t)
        t1 = time.time()
        m_, p_, e_ = features(F, K)
        mag[r0:r0 + m_.shape[0]] = m_
        ph[r0:r0 + m_.shape[0]] = p_
        en[r0:r0 + m_.shape[0]] = e_
        t["feat"] += time.time() - t1
        del F
    return K, k_auto, k_min, (mag, ph, en)


def _run(Xtr, Xte, rule, energy):
    L = Xtr.shape[1]
    N = fft_size(L)
    B = n_bins(N)
    t = new_timers()

    t0 = time.time()                       # FFT calls = offline; truncation, features and the search = online
    M, _, _, (rm, rp, re) = _train_features(Xtr, N, B, energy, t, rule)
    qm, qp, qe = test_features(Xte, N, M, t)
    nn_index = np.empty(Xte.shape[0], dtype=np.int64)
    nn_search(qm, qp, qe, rm, rp, re, nn_index)
    total = time.time() - t0
    offline = t["fft"]

    return {"nn_index": nn_index, "offline_s": offline, "online_s": total - offline,
            "extras": {"M": int(M), "stored_bytes": int(rm.nbytes + rp.nbytes + re.nbytes)}}


def run_dataset_auto(Xtr, ytr, Xte, yte, params):
    """PM + M_auto"""
    return _run(Xtr, Xte, "auto", 0.99)


def run_dataset_min(Xtr, ytr, Xte, yte, params):
    """PM + M_min"""
    return _run(Xtr, Xte, "min", float(params["energy"]))


def warmup(params):
    x = np.random.RandomState(0).randn(6, 24)
    run_dataset_auto(x, None, x, None, params)
    run_dataset_min(x, None, x, None, params)
