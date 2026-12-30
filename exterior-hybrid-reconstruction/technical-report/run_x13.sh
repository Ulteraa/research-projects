#!/usr/bin/env bash
# The classical baseline with three focal lengths and three seeds, three scenes at a time. Needs ETH3D and EXT_WORK. Usage: run_x13.sh <python> <threads>
cd "$(dirname "$0")"
for s in courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains; do echo $s; done | xargs -P 3 -I{} sh -c "nice -n 3 '$1' -B x13_classical_focal.py {} $2 2>&1 | grep --line-buffered -v '^I2\|^W2\|^E2\|^\*\*\*'"
echo "ALL DONE"
