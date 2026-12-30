#!/usr/bin/env bash
# Packed-flash-varlen lane chain B: snapshot rebuild, then fixed-boundary gates (mode quick|full) and the padded-boundary
# cost bench with the tile-compacted grid OFF and ON. One blocking call.  Usage: bash tests/_pfv_chain_b.sh [quick|full] [nobench]
set -u
T=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests
MODE="${1:-quick}"
bash "$T/_pfv_snap_build.sh" | tail -4
grep -q "SNAPSHOT_BUILD_RC=0" <(tail -2 "$HOME/flashmla_snap_pfv/build_pfv.log"; echo) 2>/dev/null
[ -f "$HOME/flashmla_snap_pfv/flash_mla/cuda_sm120.cpython-312-x86_64-linux-gnu.so" ] || { echo CHAIN_ABORT_BUILD_FAILED; grep -E "error" "$HOME/flashmla_snap_pfv/build_pfv.log" | head -20; exit 1; }
ARG=""; [ "$MODE" = quick ] && ARG=quick
bash "$T/_pfv_run.sh" snap bash -c "\"\$PY\" tests/test_varlen_fixed_boundaries.py $ARG 2>&1 | grep -E '^\[(FAILED|TIER|RESULT|INFO)\]|PASSED|FAILED|K=1024' | tail -70"
if [ "${2:-}" != nobench ]; then
  for G in 0 1; do
    echo "=== bench VARLEN_GRID=$G"
    FLASH_MLA_SM120_VARLEN_GRID=$G bash "$T/_pfv_bench.sh" snap tails
  done
fi
echo CHAIN_B_DONE
