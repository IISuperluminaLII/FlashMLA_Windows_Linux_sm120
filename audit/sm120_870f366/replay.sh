#!/usr/bin/env bash
# Run from this FlashMLA checkout on the measured workstation. Uses private build directories.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$D/../.."
export CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/usr/local/cuda-13.0 FLASH_MLA_SM120_FP8_MMA=1
source env_sm120.sh
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,power.limit,memory.used,utilization.gpu --format=csv
A=$(mktemp -d "$HOME/fmla-check.XXXXXXXX")
echo "Audit files in $A"
export PYTHONPATH="$FMLA_ROOT"
unset FLASH_MLA_AUDIT_ORDER FLASH_MLA_AUDIT_SCAN
export FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 FLASH_MLA_SM120_VARLEN_GRID=1
export FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1

"$PY" -u "$D/audit.py" installed | tee "$A/installed.log"
"$PY" -u "$D/memory.py" | tee "$A/memory.log"
"$PY" -u "$D/cross.py" save "$A/ref"
if [[ ${MODEL:-0} == 1 ]]; then
  (cd ../.. && "$PY" -u audit_numbat2b/flashmla_packed/gpu_step_bench.py --mode step --variant flash --layers 0 --shapes 4x4096 --steps 10 --block 2 --compile 0) | tee "$A/model.log"
fi
if [[ ${POWER:-0} == 1 ]]; then
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,power.draw,power.limit,clocks.sm,utilization.gpu,temperature.gpu --format=csv,nounits -lms 200 > "$A/power.csv" &
  mon=$!
  trap 'kill "$mon" 2>/dev/null || true' EXIT
  "$PY" -u "$D/audit.py" power > "$A/power.log"
  kill "$mon"
  trap - EXIT
  (cd "$A" && "$PY" "$D/power.py")
fi
mkdir -p "$A/base"
tar --exclude=csrc/cutlass --exclude='*.so*' --exclude='*.pyd' --exclude='__pycache__' -cf - csrc setup.py flash_mla patches env_sm120.sh build_wsl_sm120.sh | tar xf - -C "$A/base"
mkdir -p "$A/base/csrc/cutlass/tools/util"
cp -ar csrc/cutlass/include "$A/base/csrc/cutlass/"
cp -ar csrc/cutlass/tools/util/include "$A/base/csrc/cutlass/tools/util/"

for name in candidate offsets; do
  (cd "$A/base" && patch -p1 < "$D/$name.patch" && bash build_wsl_sm120.sh) > "$A/$name.build.log" 2>&1
  export PYTHONPATH="$A/base"
  "$PY" -u "$D/audit.py" compare | tee "$A/$name.log"
  FLASH_MLA_AUDIT_SCAN=1 FLASH_MLA_AUDIT_ORDER=1 "$PY" -u "$D/cross.py" compare "$A/ref" | tee "$A/$name.cross.log"
  if [[ $name == candidate && ${LAYER:-0} == 1 ]]; then
    "$PY" -u "$D/layer.py" compile | tee "$A/layer.log"
    if [[ ${MODEL:-0} == 1 ]]; then "$PY" -u "$D/paired.py" | tee "$A/paired.log"; fi
  fi
  (
    export FLASH_MLA_AUDIT_SCAN=1 FLASH_MLA_AUDIT_ORDER=1 FLASH_MLA_BWD_IDENTITY_NEW_CFG=9
    for test in test_accuracy_vs_sdpa test_adversarial_accuracy test_bwd_cfg9_tma_tail test_bwd_cfg4_dkdv_identity; do
      "$PY" -u tests/$test.py | tee "$A/$name.$test.log"
      grep -q '0 failed' "$A/$name.$test.log"
    done
    "$PY" -u tests/test_varlen_fixed_boundaries.py --worker fwd11_bwd9_grid | tee "$A/$name.fixed.log"
    grep -q 'failures=0$' "$A/$name.fixed.log"
    if grep -Eq '^\[(FAILED|KNOWN)\]' "$A/$name.fixed.log"; then exit 1; fi
  )
done
echo "DONE $A"

