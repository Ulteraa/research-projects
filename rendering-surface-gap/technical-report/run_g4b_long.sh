#!/usr/bin/env bash
# Longer versions of G4b, two random starts: a repair of 40,000 steps, and a first phase of 30,000 steps with fixed positions. Usage: run_g4b_long.sh <python> <parallel runs>
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{ for s in 0 1; do for q in 3 0 1; do echo "$q $s 4000 40000"; done; for q in 3 1 0; do echo "$q $s 30000 1"; done; done; } | xargs -P "$2" -L 1 nice -n 3 "$1" -B g4b_late.py
echo "ALL DONE"
