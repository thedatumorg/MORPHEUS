"""Data loading, the shared random initialization and the metrics of the clustering experiments."""
import os

import numpy as np

MAX_ITER = 100
M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def mix64(x):
    """splitmix64 finalizer (unsigned 64-bit arithmetic)"""
    z = (x + GOLDEN) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def dataset_seed(name, iteration):
    h = 0xCBF29CE484222325                                   # FNV-1a 64 of the dataset name
    for b in name.encode("utf-8"):
        h = ((h ^ b) * 0x100000001B3) & M64
    return mix64(h ^ ((iteration * GOLDEN) & M64))


def initial_assignment(seed, n, k):
    """random initial cluster of every series; the same for all partitional methods of one dataset and iteration"""
    return np.fromiter((mix64((seed + i) & M64) % k for i in range(n)), dtype=np.int64, count=n)


def fallback_table(seed, n, k, max_iter=MAX_ITER):
    """fallback[it, j] = series that becomes the centroid of cluster j in iteration it if the cluster is empty"""
    t = np.empty((max_iter, k), dtype=np.int64)
    for it in range(max_iter):
        for j in range(k):
            t[it, j] = mix64((seed ^ 0xA5A5A5A5A5A5A5A5) + it * 65536 + j & M64) % n
    return t


def list_datasets(data_dir):
    return sorted(d for d in os.listdir(data_dir)
                  if os.path.isfile(os.path.join(data_dir, d, d + "_DATA.h5"))
                  and os.path.isfile(os.path.join(data_dir, d, d + "_LABEL.h5")))


def load_dataset(data_dir, name):
    """<name>_DATA.h5 (key 'data', shape (N, L, 1)), merged train and test, already z-normalized; <name>_LABEL.h5 (key 'data')"""
    import h5py
    with h5py.File(os.path.join(data_dir, name, name + "_DATA.h5"), "r") as f:
        X = np.array(f["data"])
    with h5py.File(os.path.join(data_dir, name, name + "_LABEL.h5"), "r") as f:
        y = np.array(f["data"])
    if X.ndim == 2:
        X = X[:, :, None]
    if X.ndim != 3 or X.shape[2] != 1:
        raise ValueError("%s: expected univariate data of shape (N, L, 1), got %s" % (name, X.shape))
    return np.ascontiguousarray(X, dtype=np.float64), np.asarray(y)


def synthetic_dataset():
    """tiny dataset used only to warm up, outside every timer"""
    rng = np.random.RandomState(0)
    X = rng.randn(12, 24, 1)
    X = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    return np.ascontiguousarray(X), 3
