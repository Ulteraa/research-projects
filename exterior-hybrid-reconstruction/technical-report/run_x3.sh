#!/usr/bin/env bash
# COLMAP on all photo sets. Needs ETH3D and EXT_WORK. Usage: run_x3.sh <python> <threads>
cd "$(dirname "$0")"
for s in courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains; do nice -n 10 "$1" x3_classical.py $s "$2" 2>&1 | grep -v "^I2\|^W2"; done
