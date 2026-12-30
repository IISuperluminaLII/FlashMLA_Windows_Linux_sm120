#!/usr/bin/env bash
# Packed-flash-varlen lane: padded-boundary cost bench at {fwd 11, bwd 9}. Usage: bash tests/_pfv_bench.sh <main|snap> [layouts]
set -u
T=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests
W="${1:-snap}"
for L in ${2:-tails short}; do
  BENCH_LAYOUT=$L FLASH_MLA_SM120_FWD_MMA_CFG="${PFV_FWD:-11}" FLASH_MLA_SM120_BWD_MMA_CFG="${PFV_BWD:-9}" bash "$T/_pfv_run.sh" "$W" bash -c '"$PY" tests/bench_varlen_fixed_boundaries.py 2>&1 | grep -E "^\[INFO\]|^  B=|BENCH_DONE|Error|error" | grep -v pynvml'
done
echo PFV_BENCH_DONE
