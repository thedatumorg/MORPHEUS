#!/usr/bin/env bash
# All clustering experiments of the paper: 128 UCR datasets, 5 iterations (random initializations), one CPU core, one thread.
#   DATA=<data folder> SAVE=<output folder> CORE=<cpu id> bash run_clustering.sh
set -e
cd "$(dirname "$0")"
DATA=${DATA:-./z_norm_uni_data_concat}
SAVE=${SAVE:-./results}
CORE=${CORE:-0}
PIN=""
command -v taskset >/dev/null 2>&1 && PIN="taskset -c $CORE"          # pin to one core (Linux)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1

for i in 1 2 3 4 5; do
  # MORPHEUS (rho = 0.99) and the baselines
  for a in MORPHEUS k-Shape FASA k-Means DFT-kMeans PER-HC FCM; do
    $PIN python3 Running_baseline_iter_univariate.py -p "$DATA" -a $a -i $i -s "$SAVE"
  done
  # sensitivity to the energy ratio
  for e in 0.95 0.90; do
    $PIN python3 Running_baseline_iter_univariate.py -p "$DATA" -a MORPHEUS -e $e -i $i -s "$SAVE"
  done
done
