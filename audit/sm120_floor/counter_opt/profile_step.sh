#!/usr/bin/env bash
# Capture the main and supporting kernels in the same profiled training step.
set -eo pipefail
source env_sm120.sh
R="$FMLA_ROOT/audit/sm120_floor"
name=${1:?private build}
out=${2:?results directory}
for n in 1 2 3; do
    order=(v14 "counter_opt/$name")
    if [[ $n == 2 ]]; then order=("counter_opt/$name" v14); fi
    for shape in mixed short; do
        for build in "${order[@]}"; do
            log="$out/$n/${shape}_${build##*/}.txt"
            if ! grep -qs '^DONE' "$log"; then
                bash "$R/profile_counters.sh" "$build" "$shape" "$out/$n" step
            fi
        done
    done
done
"$PY" "$R/counter_opt/counters.py" "$out" "$name" step | tee "$out/medians.txt"
