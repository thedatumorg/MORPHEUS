"""MORPHEUS, the proposed frequency-domain-only clustering algorithm.

Offline: FFT of every series, zero-padded to 2L-1, automatic truncation
to M = max(M_auto, M_min) bins (energy ratio rho), 2M+1 numbers per series. Online: k-Means-style iterations with the PM distance (assignment) and the closed-form PM centroid (refinement)
until no label changes or 100 iterations. No inverse FFT. Phases are stored in turns (radians / (2 pi)).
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
def select_k(S, k_energy, n, B):
    """K = max(K_auto, K_min), from the statistics of the n series (S: sum of the power spectra, bins 1..B, overwritten by its mean; k_energy: per series the number of bins that hold `energy` of its energy).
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
def truncate(F, K):
    n = F.shape[0]
    out = np.empty((n, K), dtype=np.complex128)
    for i in range(n):
        for k in range(K):
            out[i, k] = F[i, k + 1]
    return out


@nb.njit
def features(Xk):
    n, K = Xk.shape
    mag = np.empty((n, K))
    ph = np.empty((n, K))
    en = np.empty(n)
    for i in range(n):
        e = 0.0
        for k in range(K):
            re = Xk[i, k].real
            im = Xk[i, k].imag
            m = math.sqrt(re * re + im * im)
            mag[i, k] = m
            ph[i, k] = math.atan2(im, re) * INV_TWO_PI
            e += m * m
        en[i] = e
    return mag, ph, en


@nb.njit(inline="always")
def beta_of(mq, pq, mr, pr):
    """beta of the pair, from the weighted standard deviation sigma of the wrapped adjacent-bin changes of the phase gap"""
    K = mq.shape[0]
    W = 0.0
    s1 = 0.0
    s2 = 0.0
    u = pq[0] - pr[0]                                       # phase gap of bin k; the change between adjacent bins is u[k+1] - u[k] (no stored phase-change array)
    for k in range(K - 1):
        w = mr[k] * mq[k]
        un = pq[k + 1] - pr[k + 1]
        d = un - u
        d -= np.floor(d + 0.5)
        u = un
        W += w
        s1 += w * d
        s2 += w * d * d
    var = 0.0
    if W > 1e-12:
        mean = s1 / W
        var = s2 / W - mean * mean
    if var < 0.0:
        var = 0.0
    score = TWO_PI * math.sqrt(var)
    return BETA_MIN + (BETA_MAX - BETA_MIN) * (1.0 - math.exp(-score / S_STAR))


@nb.njit(inline="always")
def pair_sim_moments(mq, pq, eq, mr, pr, er):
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
    u = pq[0] - pr[0]                                       # phase gap of bin k (unwrapped); change between adjacent bins = u[k+1] - u[k]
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


@nb.njit(inline="always")
def phasor(f):
    """exp(2 pi i f) for f in turns: the angle is reduced to [-pi/4, pi/4] by whole quarter turns, so cos and sin run in the fast range of the math library"""
    q = math.floor(4.0 * f + 0.5)
    th = TWO_PI * (f - 0.25 * q)
    c = math.cos(th)
    s = math.sin(th)
    qi = int(q) & 3
    if qi == 0:
        return complex(c, s)
    if qi == 1:
        return complex(-s, c)
    if qi == 2:
        return complex(-c, -s)
    return complex(s, -c)


@nb.njit
def update_centroids(idx, mag, ph, en, centroids, fallback_row):
    """Centroid computation (Algorithm 3). Every member is morphed toward the current centroid by the fraction 1 - beta of the phase gap
    of each bin, scaled to unit energy and summed; the sum divided by its norm is the new centroid. While a centroid is still all zeros
    (first iteration) the members are summed without morphing. An empty cluster takes the series fallback_row[j] as its centroid."""
    n, K = mag.shape
    k = centroids.shape[0]
    cm, cph, ce = features(centroids)                   # features of the current (not yet updated) centroids
    for j in range(k):
        cnt = 0
        for i in range(n):
            if idx[i] == j:
                cnt += 1
        if cnt == 0:
            for t in range(K):
                centroids[j, t] = mag[fallback_row[j], t] * phasor(ph[fallback_row[j], t])
            continue
        zero_center = True
        for t in range(K):
            if centroids[j, t] != 0.0:
                zero_center = False
                break
        sum_cur = np.zeros(K, dtype=np.complex128)
        for i in range(n):
            if idx[i] != j:
                continue
            w = 1.0 / (math.sqrt(en[i]) + 1e-12)
            if zero_center:
                for t in range(K):
                    sum_cur[t] += (mag[i, t] * w) * phasor(ph[i, t])
            else:
                beta = beta_of(cm[j], cph[j], mag[i], ph[i])
                for t in range(K):
                    a = cph[j, t] - ph[i, t]
                    a -= np.floor(a + 0.5)
                    sum_cur[t] += (mag[i, t] * w) * phasor(ph[i, t] + (1.0 - beta) * a)     # the member mag * exp(2 pi i ph), rotated by exp(i 2 pi (1 - beta) a)
        nrm = 0.0
        for t in range(K):
            nrm += sum_cur[t].real * sum_cur[t].real + sum_cur[t].imag * sum_cur[t].imag
        nrm = math.sqrt(nrm)
        for t in range(K):
            centroids[j, t] = sum_cur[t] / (nrm + 1e-12)


@nb.njit
def assign(centroids, mag, ph, en, distances):
    n = mag.shape[0]
    k = centroids.shape[0]
    cm, cph, ce = features(centroids)
    idx = np.empty(n, dtype=np.int64)
    for p in range(n):
        bq = 0
        bd = 1.7e308
        for q in range(k):
            sim = pair_sim_moments(cm[q], cph[q], ce[q], mag[p], ph[p], en[p])
            d = 1.0 - sim
            distances[p, q] = d
            if d < bd:
                bd = d
                bq = q
        idx[p] = bq
    return idx


def cluster(feats, k, init_idx, fallback, tm, max_iter=100):
    """Refinement and assignment until no label changes or max_iter iterations (Algorithm 4)."""
    mag, ph, en = feats
    n, M = mag.shape
    idx = init_idx.copy()
    centroids = np.zeros((k, M), dtype=np.complex128)
    distances = np.empty((n, k))
    for it in range(max_iter):
        old_idx = idx
        t0 = time.time()
        update_centroids(idx, mag, ph, en, centroids, fallback[it])
        t1 = time.time()
        idx = assign(centroids, mag, ph, en, distances)
        t2 = time.time()
        tm[0] += t1 - t0
        tm[1] += t2 - t1
        tm[2] += 1
        if np.array_equal(old_idx, idx):
            break
    return idx, centroids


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


def timed_fft(x, N, t_fft):
    """fft_rows with its wall-clock time added to t_fft[0]: the offline time is the time of the FFT calls only"""
    t0 = time.time()
    F = fft_rows(x, N)
    t_fft[0] += time.time() - t0
    return F


def offline_stage(x, rho, t_fft):
    """Offline stage: the FFT of every series (one batch of series at a time, so the spectra of all series never exist together), the automatic truncation M
    and the features (magnitudes, phases, energy) on the first M bins. One FFT per series: each batch adds to the running statistics of the truncation and
    caches its first `cap` bins, `cap` being a guess of M from the first batch (M itself if the first batch holds every series). The result does not depend on the
    batch size; only if the final M exceeds `cap` are the FFTs computed once more."""
    n, L = x.shape
    N = fft_size(L)
    B = n_bins(N)
    rows = max(1, min(n, BATCH_BYTES // (16 * N)))
    S = np.zeros(B)
    k_energy = np.empty(n, dtype=np.int64)
    if rows >= n:                          # every spectrum fits in one batch
        F = timed_fft(x, N, t_fft)
        accumulate_spectra(F, B, float(rho), S, k_energy, 0)
        M, _, _ = select_k(S, k_energy, n, B)
        return M, features(truncate(F, M))
    chunks = []                            # magnitudes and phases of the first `cap` bins, one pair per batch
    cap = 0
    for r0 in range(0, n, rows):
        F = timed_fft(x[r0:r0 + rows], N, t_fft)
        accumulate_spectra(F, B, float(rho), S, k_energy, r0)
        if cap == 0:
            nb_ = F.shape[0]
            m_first = select_k(S.copy(), k_energy[:nb_].copy(), nb_, B)[0]
            cap = min(B, 2 * m_first + 1)
        m_, p_, _ = features(truncate(F, cap))
        chunks.append((m_, p_))
        del F
    M, _, _ = select_k(S, k_energy, n, B)
    if M <= cap:
        mag = np.empty((n, M))
        ph = np.empty((n, M))
        en = np.empty(n)
        r0 = 0
        for ci in range(len(chunks)):      # copy the first M bins, releasing every batch right after it is copied: the cache is never copied whole
            m_, p_ = chunks[ci]
            chunks[ci] = None
            b = m_.shape[0]
            mag[r0:r0 + b] = m_[:, :M]
            ph[r0:r0 + b] = p_[:, :M]
            en[r0:r0 + b] = energy_first(mag[r0:r0 + b], M)
            r0 += b
            del m_, p_
        return M, (mag, ph, en)
    chunks = None                          # M above the guess: drop the cache, compute the FFTs once more
    mag = np.empty((n, M))                 # M above the guess: compute the FFTs once more
    ph = np.empty((n, M))
    en = np.empty(n)
    for r0 in range(0, n, rows):
        F = timed_fft(x[r0:r0 + rows], N, t_fft)
        m_, p_, e_ = features(truncate(F, M))
        mag[r0:r0 + m_.shape[0]] = m_
        ph[r0:r0 + m_.shape[0]] = p_
        en[r0:r0 + m_.shape[0]] = e_
        del F
    return M, (mag, ph, en)


def _pipeline(x, k, init_idx, fallback, rho):
    t_fft = [0.0]
    t0 = time.time()                       # FFT (offline), truncation and features (online); only magnitude, phase and energy are kept: 2M+1 numbers per series
    M, feats = offline_stage(x, rho, t_fft)
    tm = [0.0, 0.0, 0]
    idx, centroids = cluster(feats, k, init_idx, fallback, tm)
    total = time.time() - t0
    offline = t_fft[0]                     # offline: the FFT calls only, the rest of the run is online
    return {"labels": idx, "centroids": centroids, "runtime_s": total, "offline_s": offline,
            "extras": {"iterations": int(tm[2]), "M": int(M), "stored_bytes": int(sum(a.nbytes for a in feats))}}


# ---------------------------------------------------------------- Python interface
def MORPHEUS(X, n_clusters, rho=0.99, seed=0):
    """Cluster the z-normalized series X, of shape (N, L) or (N, L, 1), into n_clusters clusters.
    Returns (labels, centroids): labels of shape (N,), complex centroids of shape (n_clusters, M) on the M retained bins."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim == 3:
        X = np.ascontiguousarray(X[:, :, 0])
    rng = np.random.RandomState(seed)
    init_idx = rng.randint(0, n_clusters, size=X.shape[0]).astype(np.int64)
    fallback = rng.randint(0, X.shape[0], size=(100, n_clusters)).astype(np.int64)
    res = _pipeline(X, n_clusters, init_idx, fallback, rho)
    return res["labels"], res["centroids"]


# ---------------------------------------------------------------- benchmark interface
def warmup(params):
    rng = np.random.RandomState(0)
    x = rng.randn(10, 20)
    init = (np.arange(10) % 3).astype(np.int64)
    fb = np.zeros((100, 3), dtype=np.int64)
    _pipeline(x, 3, init, fb, params["energy"])


def run_dataset(X, k, init_idx, fallback, params):
    x = np.ascontiguousarray(X[:, :, 0])
    return _pipeline(x, k, init_idx, fallback, params["energy"])
