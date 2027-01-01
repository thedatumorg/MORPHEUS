#!/usr/bin/env python3
"""Synthetic datasets for the scalability experiments. Every synthetic series is new: nothing is repeated, tiled, interpolated or copied.

Model, fitted to the real series of one UCR dataset (default UWaveGestureLibraryZ: 4,478 series of length 315 in 8 classes, z-normalized, train + test):
a class-conditional smoothed bootstrap. For class c with mean mu_c and covariance Sigma_c,

    x_new = z-norm( mu_c + sqrt(1 - h^2) (a - mu_c) + h Sigma_c^(1/2) e ),     a = a random real series of class c,  e ~ N(0, I),  h = 0.5

A series longer than the base length is a concatenation of independent segments, cut at L and z-normalized again; the first segment gives the label and every
further segment draws its own class. A distance point also has q queries from an independent stream. The data are deterministic: every point has its own random
streams, salted with the point name, so running the generator again gives the same files.

Output, in the folder layout of the clustering datasets:

    <out>/SYN_<base>_n<n>_L<L>[_q<q>]/..._DATA.h5     key 'data', float64, shape (n, L, 1)
                                      /..._LABEL.h5    key 'data', int64, shape (n,)
                                      /..._QUERY.h5, ..._QLABEL.h5   the q queries (distance points only)

A point is refused when its file would exceed --max-file-gb or the working memory of FASA / SBD would exceed --max-ram-gb.
"""
import argparse
import os
import sys
import zlib

import h5py
import numpy as np

import scalability_points as sp                 # the points of the study (names, balanced_pair); --preset clustering|distance|all generates them
from scalability_points import balanced_pair, point_name

SEED = 20250101
DEFAULT_BASE = "UWaveGestureLibraryZ"
DEFAULT_BASE_DIR = "./z_norm_uni_data_concat"
DEFAULT_H = 0.5
UNIT = 32                                       # series per generation unit: a (unit, segment) has its own random stream
TAG_CANDIDATES, TAG_QUERIES = 31, 32            # two independent streams
BLOCK_BYTES = 64 * 2 ** 20                      # series are written in blocks of about 64 MB (at least one unit of series)


def parse_list(text):
    """'1000,1e4,2^10,2^10..2^20' -> [1000, 10000, 1024, 1024, 2048, ..., 1048576]: numbers, powers of two (2^k) and ranges of consecutive powers of two (2^a..2^b)"""
    out = []
    for tok in text.split(","):
        tok = tok.strip()
        if ".." in tok:
            a, b = (int(t.replace("2^", "")) for t in tok.split(".."))
            out += [2 ** e for e in range(a, b + 1)]
        elif tok.startswith("2^"):
            out.append(2 ** int(tok[2:]))
        else:
            out.append(int(float(tok)))
    return out


def fft_size(L):
    return 1 << (2 * L - 2).bit_length()        # next power of two >= 2L-1


def fasa_ram_bytes(n, L):
    """series + padded spectra + squared norms that the Numba FASA / SBD keep, without the small terms"""
    return n * (8 * L + 16 * fft_size(L) + 8)


def znorm(a):
    s = a.std(axis=1, keepdims=True)
    return (a - a.mean(axis=1, keepdims=True)) / np.where(s > 0, s, 1.0)


class Model:
    """the class-conditional smoothed bootstrap, fitted to the real series of one dataset"""

    def __init__(self, X, y, h=DEFAULT_H):
        self.h, self.L0 = h, X.shape[1]
        self.salt = 0                                                   # per-point salt of the random streams (write_point sets it from the point name: every point is an independent dataset)
        self.labels = np.unique(y)
        self.p = np.array([(y == c).mean() for c in self.labels])
        self.mu, self.real, self.root = [], [], []
        for c in self.labels:
            A = X[y == c]
            w, V = np.linalg.eigh(np.cov(A, rowvar=False))              # Sigma_c^(1/2) = V sqrt(w); the sample covariance is exact (no shrinkage: shrinking adds white noise and inflates K)
            self.mu.append(A.mean(axis=0))
            self.real.append(A)
            self.root.append(np.ascontiguousarray(V * np.sqrt(np.clip(w, 0, None))))

    def unit(self, tag, u, g):
        """segment g of series u*UNIT .. u*UNIT+UNIT-1 of stream `tag`: (UNIT, L0) z-normalised new series and the class index of every row"""
        rng = np.random.default_rng([SEED, tag, u, g, self.salt])
        cls = rng.choice(len(self.labels), size=UNIT, p=self.p)
        pick, noise = rng.random(UNIT), rng.standard_normal((UNIT, self.L0))
        out = np.empty((UNIT, self.L0))
        for k in range(len(self.labels)):
            rows = np.flatnonzero(cls == k)
            if len(rows):
                a = self.real[k][(pick[rows] * len(self.real[k])).astype(np.int64)]
                out[rows] = self.mu[k] + np.sqrt(1 - self.h ** 2) * (a - self.mu[k]) + self.h * (noise[rows] @ self.root[k].T)
        return znorm(out), cls

    def series(self, tag, u, L):
        """the UNIT series of unit u at length L: segment 0 gives the label, every further segment is an independent draw (its own class, drawn again). L need not be a multiple of the
        base length: the last gesture is cut at L and the series is z-normalised again (L = 1,024 = 3.25 gestures)"""
        j = -(-L // self.L0)
        X = np.empty((UNIT, j * self.L0))
        first, cls0 = self.unit(tag, u, 0)
        X[:, :self.L0] = first
        for g in range(1, j):
            X[:, g * self.L0:(g + 1) * self.L0] = self.unit(tag, u, g)[0]
        if L % self.L0:
            X = znorm(X[:, :L])
        return X, self.labels[cls0]

    def make(self, tag, a, b, L):
        """series a .. b-1 of stream `tag` at length L (float64 (b-a, L), labels)"""
        X, y = [], []
        for u in range(a // UNIT, (b - 1) // UNIT + 1):
            Xu, yu = self.series(tag, u, L)
            lo, hi = max(a, u * UNIT) - u * UNIT, min(b, (u + 1) * UNIT) - u * UNIT
            X.append(Xu[lo:hi])
            y.append(yu[lo:hi])
        return np.vstack(X), np.concatenate(y)


def load_base(base_dir, base):
    folder = os.path.join(base_dir, base)
    try:
        with h5py.File(os.path.join(folder, base + "_DATA.h5"), "r") as f:
            X = np.array(f["data"], dtype=np.float64)
        with h5py.File(os.path.join(folder, base + "_LABEL.h5"), "r") as f:
            y = np.array(f["data"]).astype(np.int64)
    except OSError as e:
        raise SystemExit("cannot read %s in %s (%s). Pass --base-dir <folder that contains %s/%s_DATA.h5>" % (base, base_dir, e, base, base))
    X = X.reshape(len(X), -1)
    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():                                                      # a constant raw series cannot be z-normalised (0 / 0): it is not part of the data the model is fitted to
        print("WARNING: %d non-finite base series dropped (of %d)" % (bad.sum(), len(X)), flush=True)
        X, y = X[~bad], y[~bad]
    return X, y


def check(base, n, L, base_L, max_file_gb, max_ram_gb, queries=0):
    if L < base_L:
        raise SystemExit("L = %d is shorter than the base length %d" % (L, base_L))
    file_gb, ram_gb = 8 * max(n, queries) * L / 2 ** 30, fasa_ram_bytes(n + queries, L) / 2 ** 30
    if file_gb > max_file_gb or ram_gb > max_ram_gb:
        raise SystemExit("REFUSED %s: file %.2f GB (limit %.2f), working memory (spectra of candidates and queries) %.1f GB (limit %.1f). Raise --max-file-gb / --max-ram-gb if this is intended."
                         % (point_name(base, n, L, queries), file_gb, max_file_gb, ram_gb, max_ram_gb))


def write_h5(paths, n, L, model, tag):
    """DATA and LABEL file of stream `tag`, series 0 .. n-1 at length L, written in blocks; atomic (.tmp, then rename)"""
    rows = max(UNIT, (BLOCK_BYTES // (8 * L)) // UNIT * UNIT)
    tmp = [p + ".tmp" for p in paths]
    labels = np.empty(n, dtype=np.int64)
    with h5py.File(tmp[0], "w") as f:
        d = f.create_dataset("data", shape=(n, L, 1), dtype=np.float64, chunks=(min(n, rows), L, 1))
        for a in range(0, n, rows):
            b = min(a + rows, n)
            X, y = model.make(tag, a, b, L)
            if not np.isfinite(X).all():
                raise SystemExit("non-finite values generated for %s: check the base data" % paths[0])
            d[a:b, :, 0] = X
            labels[a:b] = y
    with h5py.File(tmp[1], "w") as f:
        f.create_dataset("data", data=labels)
    for t, p in zip(tmp, paths):
        os.replace(t, p)


def write_point(out, base, model, n, L, queries=0):
    name = point_name(base, n, L, queries)
    folder = os.path.join(out, name)
    paths = [os.path.join(folder, name + s) for s in ("_DATA.h5", "_LABEL.h5")]
    qpaths = [os.path.join(folder, name + s) for s in ("_QUERY.h5", "_QLABEL.h5")] if queries else []
    if all(os.path.exists(p) for p in paths + qpaths):
        return "kept", os.path.getsize(paths[0])
    os.makedirs(folder, exist_ok=True)
    model.salt = zlib.crc32(name.encode())                           # the name carries (base, n, L, q): no two points share a single series
    write_h5(paths, n, L, model, TAG_CANDIDATES)
    if queries:
        write_h5(qpaths, queries, L, model, TAG_QUERIES)
    return "written", os.path.getsize(paths[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./scalability_data", help="output folder (default ./scalability_data)")
    ap.add_argument("--base", default=DEFAULT_BASE, help="UCR dataset the model is fitted to (default %s)" % DEFAULT_BASE)
    ap.add_argument("--base-dir", default=DEFAULT_BASE_DIR, help="folder that contains <base>/<base>_DATA.h5 and _LABEL.h5 (default ./z_norm_uni_data_concat)")
    ap.add_argument("--h", type=float, default=DEFAULT_H, help="kernel width of the smoothed bootstrap in (0, 1]: 0 = the real series, 1 = a Gaussian with the covariance of the class (default %g)" % DEFAULT_H)
    ap.add_argument("--length", type=int, default=1024, help="series length of the number sweeps (any L >= the base length; default 1,024 = 2^10)")
    ap.add_argument("--n-values", help="CLUSTERING number sweep: comma-separated numbers of series N at L = --length (e.g. 1e3,1e4,1e5,1e6,1e7)")
    ap.add_argument("--lengths", help="CLUSTERING length sweep: series lengths, numbers or powers of two or ranges (e.g. 2^10..2^20) with N = --n-for-length series")
    ap.add_argument("--n-for-length", type=int, default=1000, help="number of series of the clustering length sweep (default 1000)")
    ap.add_argument("--comparisons", help="DISTANCE number sweep: comma-separated numbers of comparisons C (e.g. 1e3,1e4,1e5,1e6,1e7) at L = --length: q queries x n candidates = C, q <= n as close to a square as the divisors of C allow (1e4: 100 x 100; 1e3: 25 x 40)")
    ap.add_argument("--distance-lengths", help="DISTANCE length sweep: series lengths, numbers or powers of two or ranges (e.g. 2^10..2^20) with --comparisons-for-length comparisons each")
    ap.add_argument("--comparisons-for-length", type=int, default=100000, help="number of comparisons of the distance length sweep (default 100,000 = 250 queries x 400 candidates)")
    ap.add_argument("--preset", choices=("clustering", "distance", "all"), help="the points of the study (scalability_points.py): number and length sweeps of the clustering study, of the distance study, or both. Use one --out folder per study")
    ap.add_argument("--small", action="store_true", help="with --preset: only the small points (smoke test)")
    ap.add_argument("--points", help="explicit points n:L or n:L:q (q queries = a distance point)")
    ap.add_argument("--max-file-gb", type=float, default=2.0, help="refuse a point whose DATA file would be larger (default 2)")
    ap.add_argument("--max-ram-gb", type=float, default=8.0, help="refuse a point whose FASA / SBD working memory would be larger (default 8)")
    args = ap.parse_args()
    if not 0 <= args.h <= 1:
        ap.error("--h must be in [0, 1]")
    X, y = load_base(args.base_dir, args.base)
    base_L = X.shape[1]
    pts = []                                                       # (n candidates, L, q queries); q = 0: a clustering point
    if args.n_values:
        pts += [(v, args.length, 0) for v in parse_list(args.n_values)]
    if args.lengths:
        pts += [(args.n_for_length, v, 0) for v in parse_list(args.lengths)]
    if args.comparisons:
        pts += [(n, args.length, q) for q, n in (balanced_pair(v) for v in parse_list(args.comparisons))]
    if args.distance_lengths:
        q, n = balanced_pair(args.comparisons_for_length)
        pts += [(n, v, q) for v in parse_list(args.distance_lengths)]
    if args.preset:
        pts += sp.select(args.preset, args.small)
    if args.points:
        pts +=[tuple(int(float(v)) for v in p.split(":")) + (0,) * (3 - len(p.split(":"))) for p in args.points.split(",")]
    if not pts:
        ap.error("give --preset, --n-values, --lengths, --comparisons, --distance-lengths or --points")
    pts = sorted(set(pts), key=lambda t: ((t[0] + t[2]) * t[1], t))
    for n, L, q in pts:                                            # check every point BEFORE writing anything
        nm = point_name(args.base, n, L, q)
        if not os.path.exists(os.path.join(args.out, nm, nm + "_DATA.h5")):
            check(args.base, n, L, base_L, args.max_file_gb, args.max_ram_gb, q)
    model = Model(X, y, args.h)
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for n, L, q in pts:
        status, size = write_point(args.out, args.base, model, n, L, q)
        total += size
        print("%-40s n=%-9d q=%-5d L=%-9d %9.1f MB  FASA/SBD working memory %7.2f GB  %s" % (point_name(args.base, n, L, q), n, q, L, size / 1e6, fasa_ram_bytes(n + q, L) / 2 ** 30, status), flush=True)
    print("%.0f MB in %s  (model fitted to %s: %d real series of length %d, k = %d classes, h = %g; every written series is new; distance points: queries from an independent stream)" % (
        total / 1e6, args.out, args.base, len(X), base_L, len(model.labels), args.h))


if __name__ == "__main__":
    sys.exit(main())
