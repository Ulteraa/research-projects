#!/bin/bash
# The fusers: training, then all tests on every second frame. Usage (environment as in README.md, OMP_NUM_THREADS=1): run_m4.sh <python> <runs at the same time> [train|test]      Finished runs are skipped.
cd "$(dirname "$0")"; export PY="$1"; N="$2"; mkdir -p out/m4
one() { [ -e "$BEV_WORK/fuser_$1_$2.pt" ] || "$PY" -u m4_fusers.py train "$1" "$2" > "out/log_m4_train_$1_$2.txt" 2>&1; echo "$(date +%H:%M) trained $1 $2: $(grep 'step 1500' "out/log_m4_train_$1_$2.txt")"; }
try() { [ -e "out/m4/$1_$2_$3.json" ] || "$PY" m4_fusers.py test "$1" "$2" "$3" 2 2>&1 | grep -E "mAP [0-9]|Error|error"; }
export -f one try
[ "$3" = test ] || for s in 0 1; do for f in gate gate+fail conv+fail fixed+fail; do echo "$f $s"; done; done | xargs -P "$N" -L 1 bash -c 'one "$0" "$1"'
[ "$3" = train ] || for c in "clean@2" "no camera map" "no laser map" "no laser map in front" "cam_black" "lidar_front"; do for f in "public 0" "gate 0" "gate+fail 0" "conv+fail 0" "fixed+fail 0" "gate 1" "gate+fail 1" "conv+fail 1" "fixed+fail 1"; do set -- $f; printf '%s\0%s\0%s\0' "$1" "$2" "$c"; done; done | xargs -0 -P "$N" -n 3 bash -c 'try "$0" "$1" "$2"'
echo DONE
