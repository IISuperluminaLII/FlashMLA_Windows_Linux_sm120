#!/usr/bin/env bash
# Packed-flash-varlen lane: GPU state of the RTX PRO 6000 only (index resolved by bench/_env.sh; the 4090 is never queried).
set -u
source /mnt/c/PyCharmProjectsSpaceConflict/150BLLM/bench/_env.sh
echo "PRO_IDX=$CUDA_VISIBLE_DEVICES PY=$PY"
/usr/lib/wsl/lib/nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
/usr/lib/wsl/lib/nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_memory --format=csv,noheader
ls -la "$HOME/flashmla_snap/flash_mla/"*.so 2>/dev/null
ls -la /mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/flash_mla/*.so 2>/dev/null
"$PY" -c "import torch, flash_mla.cuda_sm120 as e; print('torch', torch.__version__, 'EXT', e.__file__)" 2>&1 | tail -1
