#!/usr/bin/env bash
# X4 for one scene after the other, as soon as the network's cameras (X2) are there. Usage: run_x4.sh <python> ; needs ETH3D and EXT_WORK
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for s in facade electro kicker meadow office pipes playground relief relief_2 terrace terrains; do
  last=s4; [ $s = meadow ] && last=s2; until [ -e $EXT_WORK/vggt/${s}_$last.npz ]; do sleep 15; done; nice -n 5 $1 x4_hybrid.py $s 2>&1 | grep -v "^[IWE]2"
done
for s in courtyard delivery_area facade electro kicker meadow office pipes playground relief relief_2 terrace terrains; do until [ -e $EXT_WORK/vggt/${s}_c12.npz ]; do sleep 15; done; nice -n 5 $1 x4_hybrid.py $s c12 2>&1 | grep -v "^[IWE]2"; done
