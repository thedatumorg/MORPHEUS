"""PM (Phase Morphing), the proposed frequency-domain-only distance measure.

The series are zero-padded to P = 2L-1. The number of retained bins M = max(M_auto, M_min) is selected once from the training set
(automatic truncation, energy ratio rho). Each series is stored as the magnitudes and phases of its M bins and its energy.
A pair is compared in one pass: sim = sum_k w_k cos(beta * theta_k) / sqrt(E_x E_y), with beta derived from the pair, and the cosine
evaluated through the moments of the phase gaps (R = 7). Phases are stored in turns (radians / (2 pi)).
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

TWO_PI = 2.0 * math.pi
INV_TWO_PI = 1.0 / TWO_PI
S_STAR = math.pi / math.sqrt(3.0)        # sigma* of the paper
BETA_MIN = 0.05
BETA_MAX = 0.95


def fft_size(L):
    """FFT length of the zero-padded series: N = 2L-1, the shortest length that avoids circular wrap-around (no FFT runs online, so a longer N only adds bins)."""
    return 2 * L - 1


def n_bins(N):
    """positive-frequency bins 1..B without the Nyquist bin: B = N/2 - 1 for even N, (N-1)/2 for odd N"""
    return (N - 1) // 2


@nb.njit
def fft_rows(X, N):
    n = X.shape[0]
    out = np.empty((n, N), dtype=np.complex128)
    for i in range(n):
        out[i] = np.fft.fft(X[i].astype(np.complex128), N)
    return out


@nb.njit
def accumulate_spectra(F, B, energy, S, k_energy, row0):
    """Adds the power of every bin 1..B of the series in F (one batch, the series row0, row0+1, ...) to the running sum S, and stores in k_energy
    the number of bins that hold `energy` of each series' energy. Series are visited in dataset order, so S equals the sum over the whole dataset."""
    p = np.empty(B)
    for i in range(F.shape[0]):
        tot = 0.0
        for k in range(B):
            re = F[i, k + 1].real
            im = F[i, k + 1].imag
            v = re * re + im * im
            p[k] = v
            S[k] += v
            tot += v
        if tot > 0.0:
            thr = energy * tot
            c = 0.0
            cnt = 0
            for k in range(B):
                c += p[k]
                if c < thr:
                    cnt += 1
                else:
                    break
            k_energy[row0 + i] = cnt + 1
        else:
            k_energy[row0 + i] = B


@nb.njit
def select_k_stats(S, k_energy, n, B):
    """K = max(K_auto, K_min), from the statistics of the n (training) series (S: sum of the power spectra, bins 1..B, overwritten by its mean; k_energy: per series the number of bins that hold `energy` of its energy).
    K_auto: the cut that maximises mean power below / mean power above of the mean power spectrum; K_min: the median over the series of k_energy.
    Returns (K, K_auto, K_min)"""
    cum = np.empty(B)
    c = 0.0
    for k in range(B):
        S[k] /= n
        c += S[k]
        cum[k] = c
    total = cum[B - 1]
    best_ratio = -1.7e308
    k_auto = 1
    for k in range(1, B):
        mean_in = cum[k - 1] / k
        mean_out = (total - cum[k - 1]) / (B - k)
        r = mean_in / mean_out if mean_out > 0.0 else -1.0
        if r > best_ratio:
            best_ratio = r
            k_auto = k
    cnt_hist = np.zeros(B + 2, dtype=np.int64)         # median of the integers k_energy in 1..B+1 from a histogram: O(N + B) time, no sorting
    for i in range(n):
        cnt_hist[k_energy[i]] += 1
    lo = (n - 1) // 2
    hi = n // 2
    c_cnt = 0
    v_lo = -1
    v_hi = -1
    for m in range(B + 2):
        c_cnt += cnt_hist[m]
        if v_lo < 0 and c_cnt > lo:
            v_lo = m
        if c_cnt > hi:
            v_hi = m
            break
    med = 0.5 * (v_lo + v_hi)
    k_min = int(math.ceil(med))
    K = max(k_auto, k_min)
    if K > B:
        K = B
    if K < 2:
        K = 2
    return K, k_auto, k_min


@nb.njit
def select_k(F, B, energy):
    """K = max(K_auto, K_min), from the full spectra F (bins 1..B) of the training series (accumulate_spectra + select_k_stats in one call).
    Returns (K, K_auto, K_min)"""
    n = F.shape[0]
    S = np.zeros(B)
    k_energy = np.empty(n, dtype=np.int64)
    accumulate_spectra(F, B, energy, S, k_energy, 0)
    return select_k_stats(S, k_energy, n, B)


@nb.njit
def features(F, K):
    n = F.shape[0]
    mag = np.empty((n, K))
    ph = np.empty((n, K))
    en = np.empty(n)
    for i in range(n):
        e = 0.0
        for k in range(K):
            re = F[i, k + 1].real
            im = F[i, k + 1].imag
            m = math.sqrt(re * re + im * im)
            mag[i, k] = m
            ph[i, k] = math.atan2(im, re) * INV_TWO_PI
            e += m * m
        en[i] = e
    return mag, ph, en


@nb.njit
def energy_first(mag, K):
    """energy of every series on its first K bins (same summation order as in features)"""
    n = mag.shape[0]
    en = np.empty(n)
    for i in range(n):
        e = 0.0
        for k in range(K):
            m = mag[i, k]
            e += m * m
        en[i] = e
    return en


BATCH_BYTES = 8 * 1024 * 1024              # memory of the spectra of one batch of series


def timed_fft(x, N, t):
    """fft_rows with its wall-clock time added to t["fft"]: the offline time is the time of the FFT calls only"""
    t0 = time.time()
    F = fft_rows(x, N)
    t["fft"] += time.time() - t0
    return F


def new_timers():
    return {"fft": 0.0, "ksel": 0.0, "feat": 0.0}


def batch_rows(n, N):
    return max(1, min(n, BATCH_BYTES // (16 * N)))
def train_features(X, N, B, energy, t):
    """Offline stage on the training series: the FFT one batch of series at a time (the spectra of all series never exist together), the automatic truncation K and the features on bins 1..K.
    One FFT per series: each batch adds to the running statistics of the truncation and caches its first `cap` bins, `cap` being a guess of K from the first batch (K itself if the first
    batch holds every series). The result does not depend on the batch size; only if the final K exceeds `cap` are the FFTs computed once more.
    Returns (K, K_auto, K_min, (magnitude, phase, energy))."""
    n = X.shape[0]
    rows = batch_rows(n, N)
    S = np.zeros(B)
    k_energy = np.empty(n, dtype=np.int64)
    if rows >= n:                          # every spectrum fits in one batch
        F = timed_fft(X, N, t)
        t1 = time.time()
        accumulate_spectra(F, B, float(energy), S, k_energy, 0)
        K, k_auto, k_min = select_k_stats(S, k_energy, n, B)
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
        accumulate_spectra(F, B, float(energy), S, k_energy, r0)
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


def test_features(X, N, K, t):
    """(magnitude, phase, energy) of bins 1..K of the series X (the test series, or any series with K chosen beforehand), one batch of series at a time."""
    n = X.shape[0]
    rows = batch_rows(n, N)
    if rows >= n:
        F = timed_fft(X, N, t)
        t1 = time.time()
        feats = features(F, K)
        t["feat"] += time.time() - t1
        return feats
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
    return mag, ph, en


@nb.njit(inline="always")
def pair_similarity(mq, pq, eq, mr, pr, er):
    K = mq.shape[0]
    c1 = -0.5
    c2 = 1.0 / 24.0
    c3 = -1.0 / 720.0
    c4 = 1.0 / 40320.0
    c5 = -1.0 / 3628800.0
    c6 = 1.0 / 479001600.0
    c7 = -1.0 / 87178291200.0
    W = 0.0
    s1 = 0.0
    s2 = 0.0
    m0 = 0.0
    m1 = 0.0
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    m5 = 0.0
    m6 = 0.0
    m7 = 0.0
    u = pq[0] - pr[0]                                       # phase gap of bin k (unwrapped); the change between adjacent bins is u[k+1] - u[k]: no stored phase-change array
    for k in range(K - 1):
        w = mr[k] * mq[k]
        un = pq[k + 1] - pr[k + 1]
        d = un - u
        d -= np.floor(d + 0.5)
        a = u - np.floor(u + 0.5)
        u = un
        W += w
        s1 += w * d
        s2 += w * d * d
        a2 = a * a
        p = w
        m0 += p
        p *= a2
        m1 += p
        p *= a2
        m2 += p
        p *= a2
        m3 += p
        p *= a2
        m4 += p
        p *= a2
        m5 += p
        p *= a2
        m6 += p
        p *= a2
        m7 += p
    k = K - 1
    w = mr[k] * mq[k]
    a = u - np.floor(u + 0.5)
    a2 = a * a
    p = w
    m0 += p
    p *= a2
    m1 += p
    p *= a2
    m2 += p
    p *= a2
    m3 += p
    p *= a2
    m4 += p
    p *= a2
    m5 += p
    p *= a2
    m6 += p
    p *= a2
    m7 += p
    var = 0.0
    if W > 1e-12:
        mean = s1 / W
        var = s2 / W - mean * mean
    if var < 0.0:
        var = 0.0
    score = TWO_PI * math.sqrt(var)
    beta = BETA_MIN + (BETA_MAX - BETA_MIN) * (1.0 - math.exp(-score / S_STAR))
    y = (TWO_PI * beta) ** 2
    num = m0 + y * (c1 * m1 + y * (c2 * m2 + y * (c3 * m3 + y * (c4 * m4 + y * (c5 * m5 + y * (c6 * m6 + y * c7 * m7))))))
    return num / (math.sqrt(eq * er) + 1e-12)


@nb.njit
def nn_search(qm, qp, qe, rm, rp, re, nn_index):
    for i in range(qm.shape[0]):
        best = -1.7e308
        best_j = 0
        for j in range(rm.shape[0]):
            s = pair_similarity(qm[i], qp[i], qe[i], rm[j], rp[j], re[j])
            if s > best:
                best = s
                best_j = j
        nn_index[i] = best_j


# ---------------------------------------------------------------- Python interface
def auto_truncation(X, rho=0.99):
    """Automatic truncation (Algorithm 2). X: (N, L) z-normalized series. Returns (R, M): R = (magnitude, phase, energy) of the
    M retained bins of every series (phase in turns, i.e. radians / (2 pi)), M = number of retained bins."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    N = fft_size(X.shape[1])
    M, _, _, feats = train_features(X, N, n_bins(N), float(rho), new_timers())
    return feats, int(M)


def transform(X, M):
    """(magnitude, phase, energy) of bins 1..M of every series of X, with M chosen beforehand by auto_truncation."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    return test_features(X, fft_size(X.shape[1]), M, new_timers())


@nb.njit
def _distance_matrix(qm, qp, qe, rm, rp, re, out):
    for i in range(qm.shape[0]):
        for j in range(rm.shape[0]):
            out[i, j] = 1.0 - pair_similarity(qm[i], qp[i], qe[i], rm[j], rp[j], re[j])


def pm_distance_matrix(R_x, R_y):
    """PM distances (Algorithm 1) between every series of R_x and every series of R_y."""
    out = np.empty((R_x[0].shape[0], R_y[0].shape[0]))
    _distance_matrix(R_x[0], R_x[1], R_x[2], R_y[0], R_y[1], R_y[2], out)
    return out


def pm_distance(x, y, M):
    """PM distance between two z-normalized series of equal length on bins 1..M."""
    return float(pm_distance_matrix(transform(np.atleast_2d(x), M), transform(np.atleast_2d(y), M))[0, 0])


# ---------------------------------------------------------------- benchmark interface
def warmup(params):
    x = np.random.RandomState(0).randn(6, 24)
    N = fft_size(24)
    B = n_bins(N)
    F = fft_rows(x, N)
    K, _, _ = select_k(F, B, float(params["energy"]))
    m, p, e = features(F, K)
    nn_search(m, p, e, m, p, e, np.empty(6, dtype=np.int64))


def run_dataset(Xtr, ytr, Xte, yte, params):
    L = Xtr.shape[1]
    N = fft_size(L)
    B = n_bins(N)
    t = new_timers()

    t0 = time.time()                       # FFT calls = offline; truncation, features and the search = online
    K, k_auto, k_min, (rm, rp, re) = train_features(Xtr, N, B, float(params["energy"]), t)
    qm, qp, qe = test_features(Xte, N, K, t)
    nn_index = np.empty(Xte.shape[0], dtype=np.int64)
    t2 = time.time()
    nn_search(qm, qp, qe, rm, rp, re, nn_index)
    t_pair = time.time() - t2
    total = time.time() - t0
    offline = t["fft"]

    return {"nn_index": nn_index, "offline_s": offline, "online_s": total - offline,
            "breakdown": {"k_selection_s": t["ksel"], "features_s": t["feat"], "pairwise_s": t_pair},
            "extras": {"K": int(K), "K_auto": int(k_auto), "K_min": int(k_min), "n_bins": int(B), "fft_size": int(N),
                       "stored_bytes": int(rm.nbytes + rp.nbytes + re.nbytes), "raw_bytes": int(Xtr.nbytes)}}
