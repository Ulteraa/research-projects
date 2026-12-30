#!/usr/bin/env bash
# The thickness test: eight thicknesses, two random starts, three runs at a time. Needs GSSDF. Usage: run_f6b.sh <python>
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
for s in 0 1; do for h in 0.05 0.12 0.10 0.08 0.14 0.02 0.16 0.20; do echo "$h $s"; done; done | xargs -P 3 -L 1 "$1" -B f6b_slab.py
echo ALL DONE
