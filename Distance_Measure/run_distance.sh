#!/usr/bin/env bash
# All distance experiments of the paper: 128 UCR datasets, 1-NN, 5 iterations, one CPU core, one thread.
#   DATA=<UCR folder> SAVE=<output folder> CORE=<cpu id> bash run_distance.sh
set -e
cd "$(dirname "$0")"
DATA=${DATA:-./UCR_DATASETS}
SAVE=${SAVE:-./results}
CORE=${CORE:-0}
PIN=""
command -v taskset >/dev/null 2>&1 && PIN="taskset -c $CORE"          # pin to one core (Linux)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1

for i in 1 2 3 4 5; do
  # PM and the baselines (PM uses rho = 0.99)
  for m in PM ED SBD PER TROUT PhaseSlope; do
    $PIN python3 main.py -d "$DATA" -m $m -i $i -s "$SAVE"
  done
  # ablation of the truncation rule (rho = 0.99)
  for m in PM_Mauto PM_Mmin; do
    $PIN python3 main.py -d "$DATA" -m $m -i $i -s "$SAVE"
  done
  # sensitivity to the energy ratio
  for e in 0.95 0.90; do
    $PIN python3 main.py -d "$DATA" -m PM -e $e -i $i -s "$SAVE"
  done
done
