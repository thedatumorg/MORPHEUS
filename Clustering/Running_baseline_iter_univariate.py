"""Univariate time-series clustering with one algorithm (one core, one thread)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"                                  # one thread; set before numpy and numba are imported
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import argparse
import csv
import importlib
import sys

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, rand_score

from utils import dataset_seed, fallback_table, initial_assignment, list_datasets, load_dataset, synthetic_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
# name: (module, uses the energy ratio, fixed parameters)
ALGORITHMS = {
    "MORPHEUS": ("MORPHEUS.MORPHEUS", True, {}),
    "k-Shape": ("k_Shape.k_Shape", False, {}),
    "FASA": ("FASA.FASA", False, {}),
    "k-Means": ("k_Means.k_Means", False, {}),
    "DFT-kMeans": ("DFT_kMeans.DFT_kMeans", True, {}),
    "PER-HC": ("PER_HC.PER_HC", False, {}),
    "FCM": ("FCM.FCM", False, {"feature": "cp", "m": 2.0, "p": 0}),
}


def jit_signature_count():
    """number of compiled Numba specializations in the loaded modules; a change during a timed call means compile time was measured"""
    total = 0
    for module in list(sys.modules.values()):
        if getattr(module, "__file__", None) and str(module.__file__).startswith(HERE):
            total += sum(len(getattr(v, "signatures", ())) for v in list(vars(module).values()) if hasattr(v, "py_func"))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-p", "--path", default="./z_norm_uni_data_concat", help="directory with the folders <name>/<name>_DATA.h5 and <name>_LABEL.h5")
    ap.add_argument("-a", "--algo", default="MORPHEUS", choices=sorted(ALGORITHMS))
    ap.add_argument("-i", "--itr", type=int, default=1, help="iteration number; it seeds the random initialization")
    ap.add_argument("-s", "--save_path", required=True)
    ap.add_argument("-e", "--energy", type=float, default=0.99, help="energy ratio rho of MORPHEUS (default 0.99)")
    ap.add_argument("-d", "--datasets", default=None, help="comma-separated dataset names (default: every dataset)")
    args = ap.parse_args()

    module_name, uses_energy, fixed = ALGORITHMS[args.algo]
    module = importlib.import_module(module_name)
    params = dict(fixed, energy=args.energy)
    label = "%s_energy_%g" % (args.algo, args.energy) if uses_energy else args.algo

    module.warmup(params)                                  # compile outside the timers
    Xw, kw = synthetic_dataset()
    seed = dataset_seed("warmup", 0)
    module.run_dataset(Xw, kw, initial_assignment(seed, len(Xw), kw), fallback_table(seed, len(Xw), kw), params)

    names = args.datasets.split(",") if args.datasets else list_datasets(args.path)
    for name in names:
        X, y = load_dataset(args.path, name)
        k = len(set(y.tolist()))                           # number of clusters = number of classes
        seed = dataset_seed(name, args.itr)
        init_idx, fallback = initial_assignment(seed, len(X), k), fallback_table(seed, len(X), k)
        before = jit_signature_count()
        res = module.run_dataset(X, k, init_idx, fallback, params)
        if jit_signature_count() != before:                # something was compiled inside the timer: measure again
            res = module.run_dataset(X, k, init_idx, fallback, params)
        pred = res["labels"]
        ri, ari, nmi = rand_score(y, pred), adjusted_rand_score(y, pred), normalized_mutual_info_score(y, pred)
        storage = res["extras"]["stored_bytes"] / 2**20

        out_dir = os.path.join(args.save_path, label, name, "itr_%d" % args.itr)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "z_norm_uni_data_concat_runtime.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["NAME", "RI", "ARI", "NMI", "Runtime", "Storage_MB"])
            w.writerow([name, ri, ari, nmi, res["runtime_s"], storage])
        print("%-34s RI %.4f  ARI %.4f  NMI %.4f  runtime %.3fs  storage %.3f MB" % (name, ri, ari, nmi, res["runtime_s"], storage), flush=True)


if __name__ == "__main__":
    main()
