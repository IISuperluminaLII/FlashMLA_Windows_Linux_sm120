#!/usr/bin/env bash
# cuBLAS-as-attention-engine probe across the installed toolkits (12.9 / 13.0 / 13.2), PRO 6000 only.
# For each toolkit: which low-precision cudaDataType enums exist, then build + run _probe_cublas_attn.cu
# against THAT toolkit's cuBLAS (standalone binary, no torch involved).
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
for c in /usr/local/cuda-12.9 /usr/local/cuda-13.0 /usr/local/cuda-13.2; do
  echo "================ $c"
  [ -x "$c/bin/nvcc" ] || { echo "[SKIP] no nvcc"; continue; }
  ls "$c"/lib64/libcublas.so.* 2>/dev/null | head -2
  echo "-- low-precision enums in library_types.h:"
  grep -nE 'CUDA_R_(8F|4F|6F|16BF)' "$c/include/library_types.h" | sed 's/^/   /' | head -12
  HAS8=0; grep -q 'CUDA_R_8F_E4M3' "$c/include/library_types.h" && HAS8=1
  OUT="/tmp/_probe_cublas_attn_$(basename "$c")"; rm -f "$OUT"
  "$c/bin/nvcc" -std=c++17 -O3 -arch=sm_120 -DHAS_E4M3=$HAS8 -I"$c/include" -o "$OUT" "$HERE/_probe_cublas_attn.cu" \
      -L"$c/lib64" -lcublas -Xlinker -rpath -Xlinker "$c/lib64" 2>&1 | grep -vE "^$" | head -8
  rm -f "$OUT.ok"; [ -x "$OUT" ] && LD_LIBRARY_PATH="$c/lib64" "$OUT"
done
echo "CUBLAS_PROBE_DONE"
