#!/usr/bin/env bash
# Run from FlashMLA under Ubuntu WSL after the private build.
set -eo pipefail
source env_sm120.sh
R="$FMLA_ROOT/audit/sm120_floor"
name=${1:?candidate name}
out=${2:?fresh results folder}
for n in 1 2 3; do
    builds=(v14 "counter_opt/$name")
    if [[ $n == 2 ]]; then builds=("counter_opt/$name" v14); fi
    for c in uniform mixed unequal scattered; do
        for build in "${builds[@]}"; do
            bash "$R/profile_counters.sh" "$build" "$c" "$out/$n"
        done
    done
done
"$PY" "$R/counter_opt/counters.py" "$out" "$name" | tee "$out/medians.txt"
