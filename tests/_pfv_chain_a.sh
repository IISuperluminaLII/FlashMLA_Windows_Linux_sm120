#!/usr/bin/env bash
# Packed-flash-varlen lane chain A (snapshot): fixed-boundary gates (quick) + the padded-boundary cost bench at {11, 9}.
set -u
T=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests
bash "$T/_pfv_run.sh" snap bash -c '"$PY" tests/test_varlen_fixed_boundaries.py quick 2>&1 | grep -E "^\[(OK|FAILED|TIER|RESULT|INFO)\]|PASSED|FAILED" | grep -v "^\[OK\]" | tail -30'
for L in tails short; do
  BENCH_LAYOUT=$L FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 bash "$T/_pfv_run.sh" snap bash -c '"$PY" tests/bench_varlen_fixed_boundaries.py 2>&1 | grep -E "^\[INFO\]|^  B=|BENCH_DONE|Error|error"'
done
echo CHAIN_A_DONE
