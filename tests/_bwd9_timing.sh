#!/usr/bin/env bash
# Rebuild the snapshot from the main-tree backward sources and print the timing attribution at the rungs given.
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
SNAP="$HOME/flashmla_snap"
cd "$SNAP"; export PYTHONPATH="$SNAP"; source "$SNAP/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
cp "$MAIN"/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh "$MAIN"/csrc/sm120/prefill/dense/fmha_cutlass_bwd_sm120.cu "$SNAP/csrc/sm120/prefill/dense/"
bash "$SNAP/build_wsl_sm120.sh" > "$SNAP/build_9.log" 2>&1; RC=$?; echo "REBUILD_RC=$RC ($(date +%H:%M:%S))"
[ "$RC" -ne 0 ] && { grep -E ' error|error:' "$SNAP/build_9.log" | head -12; echo CHAIN_ABORT_BUILD_FAILED; exit 1; }
"$PY" tests/_patch_bwd_bench_shape.py >/dev/null 2>&1
for cfg in ${*:-8 9}; do
  export FLASH_MLA_SM120_BWD_MMA_CFG="$cfg"
  echo "=== timing CFG=$cfg 128/128 b=8 H=32"; FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 BENCH_B=8 BENCH_H=32 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "BWD-TIMING|BWD-WALL|BWD-ISSUE" | tail -3
  echo "=== timing CFG=$cfg 192/128"; FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 "$PY" tests/bench_mla_192_e2e.py 2>&1 | grep -E "BWD-TIMING|BWD-WALL|BWD-ISSUE" | tail -3
done
echo TIMING9_DONE
