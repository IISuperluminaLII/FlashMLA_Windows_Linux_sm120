#!/usr/bin/env bash
# Packed-flash-varlen lane: MAIN-tree rebuild of the .so the 150BLLM env imports (fp8 tensor-math opt-in kept ON, as
# the main .so was built; env nvcc 13.0 through env_sm120.sh, never the cu13.2 toolkit). No GPU work. One command.
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
cd "$MAIN"
export FLASH_MLA_SM120_FP8_MMA=1
echo "=== main-tree build ($(date +%H:%M:%S))"
bash "$MAIN/build_wsl_sm120.sh" > "$MAIN/build_main_pfv_inner.log" 2>&1; RC=$?
grep -E ' error|error:|BUILD_STALE|\[WARN\] nvcc|BUILD_START' "$MAIN/build_main_pfv_inner.log" | grep -v FutureWarning | head -10
tail -n 2 "$MAIN/build_main_pfv_inner.log"
echo "MAIN_BUILD_RC=$RC ($(date +%H:%M:%S))"
