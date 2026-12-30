#!/usr/bin/env bash
# All runs of VGGT, one after the other (resumable). Needs ETH3D, EXT_WORK, VGGT_SRC (public code) and VGGT_WEIGHTS (model.safetensors). Usage: run_x2.sh <python> <threads>
cd "$(dirname "$0")"; exec nice -n 6 "$1" x2_vggt_runs.py "$2"
