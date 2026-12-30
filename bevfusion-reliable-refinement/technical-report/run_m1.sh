#!/bin/bash
# All feature runs of paper 5, one after the other (resumable). Usage: MMDET3D=... NUS=... BEV_CKPT=... BEV_WORK=... run_m1.sh <python> <threads>
cd "$(dirname "$0")"; export OMP_NUM_THREADS=$2
M1_EVERY=1 nice -n 9 $1 m1_features.py val clean $2 all 2>&1 | grep -E "per sample|DONE|Error|error"
export M1_EVERY=2
for j in "train clean" "val cam_black" "val lidar_front" "val cam_front" "val lidar_beams" "val yaw2"; do nice -n 9 $1 m1_features.py $j $2 all 2>&1 | grep -E "per sample|DONE|Error|error"; done
echo ALLDONE
