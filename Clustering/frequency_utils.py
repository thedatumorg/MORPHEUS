"""Spectral representations of the frequency-domain-only clustering baselines. No truncation or morphing of MORPHEUS is used here.
PER: the periodogram distance as in diss.PER of the R package TSclust. NP / LNP / cepstral features and fuzzy C-means:
Maharaj and D'Urso (2011).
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

TAPER = 0.1                                           # spec.pgram default


def nextn(n):
    """R's nextn(n, factors = c(2, 3, 5)): smallest integer >= n that factors into 2, 3 and 5"""
    m = n
    while True:
        r = m
        for p in (2, 3, 5):
            while r % p == 0:
                r //= p
        if r == 1:
            return m
        m += 1


@nb.njit
def periodograms(X, Np, taper):
    """spec.pgram(x, plot = FALSE)$spec for every row of X (defaults: detrend = TRUE, taper, fast padding to Np, no kernel); returns the floor(Np/2) positive-frequency values"""
    n, L = X.shape
    Nspec = Np // 2
    out = np.empty((n, Nspec))
    m = int(math.floor(L * taper))
    w = np.empty(m)
    for j in range(m):                                # spec.taper: 0.5 * (1 - cos(pi * (2j - 1) / (2m))), j = 1..m
        w[j] = 0.5 * (1.0 - math.cos(math.pi * (2 * (j + 1) - 1) / (2.0 * m)))
    u2 = 1.0 - (5.0 / 8.0) * taper * 2.0
    sumt2 = L * (float(L) * L - 1.0) / 12.0
    buf = np.zeros(Np, dtype=np.complex128)
    for i in range(n):
        mean = 0.0
        for t in range(L):
            mean += X[i, t]
        mean /= L
        st = 0.0
        for t in range(L):
            st += X[i, t] * ((t + 1) - (L + 1) / 2.0)
        for t in range(Np):
            buf[t] = 0.0
        for t in range(L):
            v = X[i, t] - mean - st * ((t + 1) - (L + 1) / 2.0) / sumt2
            if t < m:
                v *= w[t]
            elif t >= L - m:
                v *= w[L - 1 - t]
            buf[t] = v
        F = np.fft.fft(buf)
        for k in range(Nspec):
            re = F[k + 1].real
            im = F[k + 1].imag
            out[i, k] = (re * re + im * im) / (L * 1.0) / u2
    return out


@nb.njit(inline="always")
def per_dist(a, b):
    """Euclidean distance between two periodograms, divided by their length (diss.PER)"""
    s = 0.0
    for k in range(a.shape[0]):
        d = a[k] - b[k]
        s += d * d
    return math.sqrt(s) / a.shape[0]


@nb.njit
def per_condensed(P):
    """scipy 'condensed' distance vector (upper triangle, row by row) of all pairs"""
    n = P.shape[0]
    out = np.empty(n * (n - 1) // 2)
    c = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            out[c] = per_dist(P[i], P[j])
            c += 1
    return out


@nb.njit
def np_features(X, use_log):
    """Normalized periodogram NP(w_j) (Maharaj & D'Urso, Information Sciences 181 (2011), Eq. (3)) at the Fourier frequencies w_j = 2 pi j / T, j = 1 .. K, K = [(T-1)/2], of every series; use_log = 1 returns the log normalized
    periodogram LNP = log NP. NP = (1/pi) (1 + 2 sum_h r_h cos(h w_j)) with the sample autocorrelations r_h, which equals |DFT_j(x - mean)|^2 / (pi T c0), c0 = the sample variance (the FFT form of the same quantity;
    checked against the autocorrelation form). Whole series, length T, no padding, no taper, no detrending (the paper uses none)."""
    n, L = X.shape
    K = (L - 1) // 2
    out = np.zeros((n, K))
    for i in range(n):
        mean = 0.0
        for t in range(L):
            mean += X[i, t]
        mean /= L
        c0 = 0.0
        xc = np.empty(L, dtype=np.complex128)
        for t in range(L):
            v = X[i, t] - mean
            xc[t] = v
            c0 += v * v
        c0 /= L
        if c0 <= 0.0:
            continue
        F = np.fft.fft(xc)
        for j in range(K):
            re = F[j + 1].real
            im = F[j + 1].imag
            v = (re * re + im * im) / (math.pi * L * c0)
            if use_log == 1:
                out[i, j] = math.log(v) if v > 1e-300 else math.log(1e-300)
            else:
                out[i, j] = v
    return out


@nb.njit
def fcm(Fe, c, m, U0, tau, max_iter):
    """Fuzzy C-means of Bezdek in the form of Maharaj & D'Urso (2011), Sec. 3.1.3: centroids s_k = sum_i u_is^m f_ik / sum_i u_is^m; memberships u_is = 1 / sum_s' (d2_is / d2_is')^(1/(m-1)) with the squared Euclidean distance
    d2_is of series i to centroid s; stop when the largest change of a membership is below tau (or after max_iter iterations). A series at distance 0 from a centroid gets that membership (shared equally if several)."""
    n, K = Fe.shape
    U = U0.copy()
    cent = np.zeros((c, K))
    d2 = np.empty(c)
    pw = 1.0 / (m - 1.0)
    it = 0
    for it in range(max_iter):
        for s in range(c):
            den = 0.0
            for k in range(K):
                cent[s, k] = 0.0
            for i in range(n):
                w = U[i, s] ** m
                den += w
                for k in range(K):
                    cent[s, k] += w * Fe[i, k]
            if den > 0.0:
                for k in range(K):
                    cent[s, k] /= den
        maxdiff = 0.0
        for i in range(n):
            nz = 0
            for s in range(c):
                a = 0.0
                for k in range(K):
                    d = Fe[i, k] - cent[s, k]
                    a += d * d
                d2[s] = a
                if a <= 0.0:
                    nz += 1
            for s in range(c):
                if nz > 0:
                    u = (1.0 / nz) if d2[s] <= 0.0 else 0.0
                else:
                    tot = 0.0
                    for s2 in range(c):
                        tot += (d2[s] / d2[s2]) ** pw
                    u = 1.0 / tot
                diff = abs(u - U[i, s])
                if diff > maxdiff:
                    maxdiff = diff
                U[i, s] = u
        if maxdiff < tau:
            break
    return U, it + 1, cent


@nb.njit
def cp_features(X, p):
    """Cepstral coefficients w_h, h = 1 .. p, of every series (Maharaj & D'Urso 2011, Eq. 6-7: w_h = integral_0^1 log f(w) cos(2 pi h w) dw, the Fourier coefficients of the log spectral density). Sample version: the integral
    is the Riemann sum over the Fourier frequencies w_j = j / T of the log periodogram, w_h = (1/T) sum_{j=1}^{T-1} log P_j cos(2 pi h j / T) (the j = 0 term is excluded: the periodogram of a mean-removed series is 0 there).
    The normalisation of the periodogram only adds a constant to log P_j, which changes w_0 only, not w_h (h >= 1). p is capped at the number of Fourier frequencies K = [(T-1)/2]."""
    n, L = X.shape
    K = (L - 1) // 2
    m = p if p < K else K
    out = np.zeros((n, m))
    for i in range(n):
        mean = 0.0
        for t in range(L):
            mean += X[i, t]
        mean /= L
        xc = np.empty(L, dtype=np.complex128)
        c0 = 0.0
        for t in range(L):
            v = X[i, t] - mean
            xc[t] = v
            c0 += v * v
        if c0 <= 0.0:
            continue
        F = np.fft.fft(xc)
        a = np.zeros(L, dtype=np.complex128)
        for j in range(1, L):
            re = F[j].real
            im = F[j].imag
            v = (re * re + im * im) / (math.pi * L * (c0 / L))
            a[j] = math.log(v) if v > 1e-300 else math.log(1e-300)
        w = np.fft.ifft(a)
        for h in range(m):
            out[i, h] = w[h + 1].real
    return out
