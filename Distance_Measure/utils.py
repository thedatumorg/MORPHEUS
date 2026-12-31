"""Data loading for the 1-NN experiments."""
import os

import numpy as np

STD_EPS = 1e-8                                            # series with a smaller std are flat and become all zeros


def list_datasets(data_dir):
    return sorted(d for d in os.listdir(data_dir)
                  if os.path.isfile(os.path.join(data_dir, d, d + "_TRAIN"))
                  and os.path.isfile(os.path.join(data_dir, d, d + "_TEST")))


def z_normalize(X):
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    flat = std < STD_EPS
    Z = (X - mean) / np.where(flat, 1.0, std)
    Z[flat[:, 0]] = 0.0
    return np.ascontiguousarray(Z)


def _read_split(path):
    data = np.loadtxt(path, delimiter=",", ndmin=2, dtype=np.float64)
    return np.ascontiguousarray(data[:, 1:]), data[:, 0].copy()


def load_dataset(data_dir, name):
    """predefined train-test split, every series z-normalized. Returns Xtr, ytr, Xte, yte."""
    Xtr, ytr = _read_split(os.path.join(data_dir, name, name + "_TRAIN"))
    Xte, yte = _read_split(os.path.join(data_dir, name, name + "_TEST"))
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        raise ValueError("%s contains NaN values (equal-length, complete series are expected)" % name)
    return z_normalize(Xtr), ytr, z_normalize(Xte), yte


def synthetic_dataset():
    """tiny dataset used only to warm up, outside every timer"""
    rng = np.random.RandomState(0)
    return z_normalize(rng.randn(8, 24)), np.arange(8.0), z_normalize(rng.randn(5, 24)), np.arange(5.0)
