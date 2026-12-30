#!/usr/bin/env bash
# Backward baseline for the CFG=9 work: timing attribution (diag 94) then the 128/128 and 192/128 benches at
# the rungs given (default 8). Foreground, snapshot tree. Usage: bash tests/_bwd9_base.sh [rungs...]
set -u
SNAP="$HOME/flashmla_snap"
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
bash /mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests/_snap_chain_bwd_timing.sh "$SNAP" 2>&1 | grep -vE "FutureWarning|pynvml|^'"
cd "$SNAP"; export PYTHONPATH="$SNAP"; source "$SNAP/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
for cfg in ${*:-8}; do
  export FLASH_MLA_SM120_BWD_MMA_CFG="$cfg"
  echo "=== BWD_CFG=$cfg  128/128 b=2 H=8"; BENCH_B=2 BENCH_H=8 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=" | tail -4
  echo "=== BWD_CFG=$cfg  128/128 b=8 H=32"; BENCH_B=8 BENCH_H=32 "$PY" tests/bench_bwd_vs_sdpa.py 2>&1 | grep -E "b=.*S=" | tail -4
  echo "=== BWD_CFG=$cfg  192/128 e2e"; "$PY" tests/bench_mla_192_e2e.py 2>&1 | grep -E "b=.*S=" | tail -4
done
echo BASE_DONE
