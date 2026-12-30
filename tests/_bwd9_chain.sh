#!/usr/bin/env bash
# CFG=9 backward closed loop on the WSL snapshot (foreground): copy sources + tests, build, gates
# (identity 9 vs 2 + fp32 reference, tail isolation + liveness), timing attribution, A/B bench 8 vs 9.
# Usage: bash tests/_bwd9_chain.sh [gates|bench|all]   (default all)
set -u
MODE="${1:-all}"
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
SNAP="$HOME/flashmla_snap"
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
cd "$SNAP"; export PYTHONPATH="$SNAP"; source "$SNAP/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
cp "$MAIN"/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh "$MAIN"/csrc/sm120/prefill/dense/fmha_cutlass_bwd_sm120.cu "$SNAP/csrc/sm120/prefill/dense/"
cp "$MAIN"/tests/test_bwd_cfg9_tma_tail.py "$MAIN"/tests/test_bwd_cfg4_dkdv_identity.py "$SNAP/tests/"
bash "$SNAP/build_wsl_sm120.sh" > "$SNAP/build_9.log" 2>&1; RC=$?; echo "REBUILD_RC=$RC ($(date +%H:%M:%S))"
[ "$RC" -ne 0 ] && { grep -E ' error|error:' "$SNAP/build_9.log" | head -12; echo CHAIN_ABORT_BUILD_FAILED; exit 1; }
"$PY" tests/_patch_bwd_bench_shape.py >/dev/null 2>&1
if [ "$MODE" != bench ]; then
  echo "=== gate: tail isolation + liveness"; "$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E "^\[(OK|FAILED|RESULT)\]|rc=|Error|error" | tail -24
  echo "=== gate: identity 9 vs 2 + fp32 reference"; FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" tests/test_bwd_cfg4_dkdv_identity.py 2>&1 | grep -E "FAILED|RESULT|Error" | tail -12
fi
if [ "$MODE" != gates ]; then
  for cfg in 8 9; do
    export FLASH_MLA_SM120_BWD_MMA_CFG="$cfg"
    echo "=== timing CFG=$cfg 128/128 b=8 H=32"; FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 BENCH_B=8 BENCH_H=32 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "BWD-TIMING|BWD-WALL|BWD-ISSUE" | tail -3
    echo "=== timing CFG=$cfg 192/128"; FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 "$PY" tests/bench_mla_192_e2e.py 2>&1 | grep -E "BWD-TIMING|BWD-WALL|BWD-ISSUE" | tail -3
    echo "=== bench CFG=$cfg 128/128 b=2 H=8"; BENCH_B=2 BENCH_H=8 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=" | tail -3
    echo "=== bench CFG=$cfg 128/128 b=8 H=32"; BENCH_B=8 BENCH_H=32 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=" | tail -3
    echo "=== bench CFG=$cfg 192/128 e2e"; "$PY" tests/bench_mla_192_e2e.py 2>&1 | grep -E "b=.*S=" | tail -3
  done
fi
echo BWD9_CHAIN_DONE
