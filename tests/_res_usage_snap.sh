#!/usr/bin/env bash
# ptxas resource usage of the SNAPSHOT build's backward kernels (CPU only).
set -u
SNAP="$HOME/flashmla_snap"; source "$SNAP/env_sm120.sh"
SO="$(ls "$SNAP"/flash_mla/cuda_sm120*.so | head -1)"
"${CUDA_HOME}/bin/cuobjdump" -res-usage "$SO" 2>/dev/null | grep -A1 -E "fmha_bwd_mma_dkdv" | grep -E "Function|REG" | paste - - | sed -E 's/Function (_ZN[A-Za-z0-9_]*dkdv[a-z_]*kernel)[A-Za-z0-9_]*I(.*)EEv.*: *$/\1 <\2>/' | sed -E 's/Fatbin.*//' | awk '{print}' | cut -c1-330 | grep -E "tma|Li8E|Li9" | head -40
