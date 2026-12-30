#!/usr/bin/env bash
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../env_sm120.sh"
cd "$FMLA_ROOT"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
for bw in 8 9; do
  FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=$bw "$PY" tests/bench_model_shapes_vs_sdpa.py 2>&1 | grep -E "INFO|ours is|DONE|Error|error"
done
