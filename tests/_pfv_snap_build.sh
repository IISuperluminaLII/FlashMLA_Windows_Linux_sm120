#!/usr/bin/env bash
# Packed-flash-varlen lane: isolated WSL-native snapshot build (flashmla-snapshot-build procedure) in its OWN
# directory, fp8 tensor-math opt-in kept ON like the main-tree .so. One blocking call.
# Usage: bash tests/_pfv_snap_build.sh            (rsync the main tree -> $HOME/flashmla_snap_pfv, incremental build)
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
SNAP="${PFV_SNAP:-$HOME/flashmla_snap_pfv}"
mkdir -p "$SNAP"
# build/ is kept in the snapshot (not deleted) so unchanged TUs are not recompiled.
rsync -a --exclude build/ --exclude .git/ --exclude '*.so' --exclude '*.prebuild_bak' --exclude __pycache__/ \
      --exclude '*.egg-info/' --exclude audit/ --exclude '*.log' --exclude '*.exe' --exclude '*.lib' --exclude '*.exp' \
      "$MAIN/" "$SNAP/"
echo "SNAPSHOT_AT $SNAP ($(date +%H:%M:%S))"
cd "$SNAP"
export FLASH_MLA_SM120_FP8_MMA=1
bash build_wsl_sm120.sh > "$SNAP/build_pfv.log" 2>&1
RC=$?
grep -E ' error|error:|BUILD_STALE|\[WARN\] nvcc' "$SNAP/build_pfv.log" | grep -v FutureWarning | head -12
tail -n 3 "$SNAP/build_pfv.log"
grep -E "BUILD_START" "$SNAP/build_pfv.log"
echo "SNAPSHOT_BUILD_RC=$RC ($(date +%H:%M:%S))"
