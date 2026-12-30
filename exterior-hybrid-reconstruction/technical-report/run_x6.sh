#!/bin/bash
# Dense test on the 12 consecutive photos of every scene, two scenes at a time. Usage: ETH3D=... EXT_WORK=... run_x6.sh <python>
cd "$(dirname "$0")"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
one() { until [ -f "out/x4_$2.json" ] && grep -q '"c12"' "out/x4_$2.json"; do sleep 20; done; [ -f "out/x6_$2_c12.json" ] || nice -n 6 "$1" x6_dense.py "$2" c12 2>&1 | grep -v "^[IWE]2"; }
export -f one
printf "%s\n" courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains | xargs -P 2 -I{} bash -c 'one "$0" {}' "$1"
echo ALLDONE
