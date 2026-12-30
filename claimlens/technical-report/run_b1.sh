#!/bin/bash
# Runs the re-test, one model after the other. Usage: run_b1.sh <scratch folder> [threads]
export LLAMA_ARG_CACHE_RAM=0   # no second copy of old prompts in memory; does not change any answer
S=$1; TH=${2:-8}; PY="${PYTHON:-python3} -I"; cd "$(dirname "$0")"
r(){ until [ -e $S/qwen/ready_$1 ]; do sleep 20; done; nice -n 10 $PY b1_retest.py $S/musci/test_set.jsonl $S/musci $S/llama/bin/llama-server $S/qwen $1 $2 test $TH 8111; }
r 2B full; r 2B text; r 4B full; r 4B text; r 8B full; r 8B text; r 2B caption; r 4B caption; r 8B caption
