#!/usr/bin/env bash
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../env_sm120.sh"
cd "$FMLA_ROOT/tests"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120 -o /tmp/_probe_power_mix _probe_power_mix.cu 2>&1 | grep -E "error"
SAMP=/tmp/_power_mix_samples.csv
nvidia-smi -i 0 --query-gpu=power.draw,clocks.sm --format=csv,noheader,nounits -lms 1000 > "$SAMP" 2>/dev/null &
SPID=$!
/tmp/_probe_power_mix
kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
echo "power W / clocks.sm MHz, 1 s samples (each variant runs ~8 s, in the order printed):"
tr '\n' ' ' < "$SAMP" | sed 's/, /\//g'; echo
