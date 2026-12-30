#!/usr/bin/env bash
# Rebuild the snapshot and A/B the 128/128 (b=8 H=32) + 192/128 benches over "label:ENV=VAL,..." variants.
# Usage: bash tests/_bwd9_ab.sh "9:FLASH_MLA_SM120_BWD_MMA_CFG=9" "noB1:FLASH_MLA_SM120_BWD_MMA_CFG=9,FLASH_MLA_SM120_BWD_MMA_DIAG_NOB1=1"
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
SNAP="$HOME/flashmla_snap"
cd "$SNAP"; export PYTHONPATH="$SNAP"; source "$SNAP/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
cp "$MAIN"/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh "$MAIN"/csrc/sm120/prefill/dense/fmha_cutlass_bwd_sm120.cu "$SNAP/csrc/sm120/prefill/dense/"
bash "$SNAP/build_wsl_sm120.sh" > "$SNAP/build_9.log" 2>&1; RC=$?; echo "REBUILD_RC=$RC ($(date +%H:%M:%S))"
[ "$RC" -ne 0 ] && { grep -E ' error|error:' "$SNAP/build_9.log" | head -12; echo CHAIN_ABORT_BUILD_FAILED; exit 1; }
"$PY" tests/_patch_bwd_bench_shape.py >/dev/null 2>&1
for var in "$@"; do
  label="${var%%:*}"; envs="${var#*:}"
  echo "=== $label"
  ( IFS=','; for kv in $envs; do export "$kv"; done
    BENCH_B=8 BENCH_H=32 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=" | tail -3 | cut -c1-60
    BENCH_B=2 BENCH_H=8 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=4096" | tail -1 | cut -c1-60
    "$PY" tests/bench_mla_192_e2e.py 2>&1 | grep -E "b=.*S=4096" | tail -1 )
done
echo AB9_DONE
