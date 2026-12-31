"""1-NN classification on the UCR archive with one distance measure (one core, one thread)."""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"                                  # one thread; set before numpy and numba are imported
os.environ["NUMBA_LOOP_VECTORIZE"] = "0"
os.environ["NUMBA_SLP_VECTORIZE"] = "0"
import argparse
import csv
import importlib
import sys
import time

import numpy as np

from utils import list_datasets, load_dataset, synthetic_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = "distance_measures."
# name: (module, function, uses the energy ratio)
MEASURES = {
    "PM": ("frequency_domain.PM", "run_dataset", True),
    "ED": ("lock_step.ED", "run_dataset", False),
    "SBD": ("sliding.SBD", "run_dataset", False),
    "PER": ("frequency_domain.PER", "run_dataset", False),
    "TROUT": ("frequency_domain.TROUT", "run_dataset", False),
    "PhaseSlope": ("frequency_domain.PhaseSlope", "run_dataset", False),
    "PM_Mauto": ("frequency_domain.PM_ablation", "run_dataset_auto", False),
    "PM_Mmin": ("frequency_domain.PM_ablation", "run_dataset_min", True),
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
    ap.add_argument("-d", "--data", default="./UCR_DATASETS", help="directory with the folders <name>/<name>_TRAIN and <name>_TEST")
    ap.add_argument("-m", "--metric", default="PM", choices=sorted(MEASURES))
    ap.add_argument("-p", "--problem", default="*", help="dataset name, or * for every dataset (default)")
    ap.add_argument("-e", "--energy", type=float, default=0.99, help="energy ratio rho of PM (default 0.99)")
    ap.add_argument("-i", "--itr", type=int, default=1, help="iteration number (repetition of the timing)")
    ap.add_argument("-s", "--save_path", required=True)
    args = ap.parse_args()

    module_name, function, uses_energy = MEASURES[args.metric]
    module = importlib.import_module(PKG + module_name)
    run = getattr(module, function)
    params = {"energy": args.energy}
    label = "%s_energy_%g" % (args.metric, args.energy) if uses_energy else args.metric

    module.warmup(params)                                  # compile outside the timers
    run(*synthetic_dataset(), params)

    names = list_datasets(args.data) if args.problem == "*" else [args.problem]
    for name in names:
        Xtr, ytr, Xte, yte = load_dataset(args.data, name)
        before = jit_signature_count()
        res = run(Xtr, ytr, Xte, yte, params)
        if jit_signature_count() != before:                # something was compiled inside the timers: measure again
            res = run(Xtr, ytr, Xte, yte, params)
        acc = float((ytr[res["nn_index"]] == yte).mean())
        offline, online = res["offline_s"], res["online_s"]
        storage = res["extras"]["stored_bytes"] / 2**20
        M = res["extras"].get("M", res["extras"].get("K", ""))

        out_dir = os.path.join(args.save_path, label, name, "itr_%d" % args.itr)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "classification_results.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["problem", "acc", "runtime", "offline_runtime", "online_runtime", "storage_mb", "bins"])
            w.writerow([name, acc, offline + online, offline, online, storage, M])
        print("%-34s acc %.4f  runtime %.4fs  storage %.3f MB" % (name, acc, offline + online, storage), flush=True)


if __name__ == "__main__":
    main()
