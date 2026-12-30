#!/usr/bin/env bash
# Packed-flash-varlen lane chain C: snapshot rebuild, quick gates, CFG=9 backward wall split (grid off/on), bench grid on.
set -u
T=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests
bash "$T/_pfv_chain_b.sh" quick nobench | grep -v "^\[INFO\] EXT" | tail -14
for G in 0 1; do
  echo "=== wall split VARLEN_GRID=$G"
  FLASH_MLA_SM120_VARLEN_GRID=$G FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 \
    bash "$T/_pfv_run.sh" snap bash -c '"$PY" tests/_pfv_diag_timing.py 2>&1 | grep -E "^===|whole call|BWD-WALL" | cut -c1-120 | awk "/^===/{p=1} p" | grep -A2 "^===" | grep -v "^--"'
done
if [ "${1:-}" = bench ]; then FLASH_MLA_SM120_VARLEN_GRID=1 bash "$T/_pfv_bench.sh" snap tails; fi
echo CHAIN_C_DONE
