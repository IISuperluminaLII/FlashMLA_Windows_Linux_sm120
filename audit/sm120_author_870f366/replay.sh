#!/usr/bin/env bash
# Build and test a scratch copy on the audited workstation. No install or trainer.
set -euo pipefail
D=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$D/../.."
export CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 CUDA_HOME=/usr/local/cuda-13.0 FLASH_MLA_SM120_FP8_MMA=1
source env_sm120.sh
for k in "${!FLASH_MLA_SM120_@}"; do
    if [[ "$k" != FLASH_MLA_SM120_FP8_MMA ]]; then unset "$k"; fi
done
export ORIGINAL_MLA="$FMLA_ROOT"
A=$(mktemp -d "$HOME/fmla-author.XXXXXXXX")
echo "Private results and build directory $A"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,uuid,power.limit,memory.used,utilization.gpu --format=csv
cp "$D"/*.py "$A/"
for p in lib.py test_fmha_sm100.py; do
    git show "7f55c7151acfeaacfd610c022aaa26f836c9fac1:tests/$p" > "$A/$p"
done
nvcc -arch=sm_120 "$D/device.cu" -o "$A/device"
"$A/device" | tee "$A/device.log"
nvcc -arch=sm_120 "$D/optin.cu" -o "$A/optin"
"$A/optin" | tee "$A/optin.log"
run_case() {
    local log="$A/$1.log"
    shift
    "$PY" -u "$@" 2>&1 | tee "$log"
}
# The control's fixed-length and grouped tests fail at 870f366. Record each result,
# and require a completed report even for failing controls.
(
    export PYTHONPATH="$FMLA_ROOT"
    export FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 FLASH_MLA_SM120_VARLEN_GRID=1
    export FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1
    
    run_case cross_before "$A/cross.py" save "$A/crossrefs"
    run_case launchtrace_before "$A/launchtrace.py" --control
    if [[ ${CONTROL:-1} == 1 ]]; then
        run_case sentinel_before "$A/check_fixed.py" || grep -q '^RESULT ' "$A/sentinel_before.log"
        run_case original "$A/upstream.py" || grep -q '^RESULT ' "$A/original.log"
        run_case gqa_before "$A/gqa.py" 4096 || grep -q '^RESULT ' "$A/gqa_before.log"
    fi
)
mkdir -p "$A/auto"
tar --exclude=csrc/cutlass --exclude='*.so*' --exclude='*.pyd' --exclude='__pycache__' -cf - csrc setup.py flash_mla patches env_sm120.sh build_wsl_sm120.sh | tar xf - -C "$A/auto"
mkdir -p "$A/auto/csrc/cutlass/tools/util"
cp -ar csrc/cutlass/include "$A/auto/csrc/cutlass/"
cp -ar csrc/cutlass/tools/util/include "$A/auto/csrc/cutlass/tools/util/"

(
    cd "$A/auto"
    # Normalize the Windows pybind.cpp in the private copy only.
    sed -i 's/\r$//' csrc/pybind.cpp
    patch --batch --fuzz=0 -p1 < "$D/automatic.patch"
    bash build_wsl_sm120.sh
) > "$A/auto_build.log" 2>&1 || { tail -30 "$A/auto_build.log"; exit 1; }
sha256sum flash_mla/cuda_sm120*.so "$A/auto/flash_mla"/cuda_sm120*.so
export PYTHONPATH="$A/auto"
run_case sentinel_auto "$A/check_fixed.py"
run_case grouped_auto "$A/grouped.py"
run_case cross_auto "$A/cross.py" compare "$A/crossrefs"
run_case automatic "$A/automatic.py"
run_case repeat "$A/automatic.py"
run_case memory "$A/memory.py"
run_case launchtrace "$A/launchtrace.py"
run_case upstream_auto "$A/upstream.py"
run_case gqa_auto "$A/gqa.py" 4096 8192
export FLASH_MLA_BWD_IDENTITY_NEW_CFG=9
for t in test_accuracy_vs_sdpa test_adversarial_accuracy test_bwd_cfg9_tma_tail test_bwd_cfg4_dkdv_identity; do
    run_case "$t" "tests/$t.py"
    grep -q '0 failed' "$A/$t.log"
done
run_case fixed tests/test_varlen_fixed_boundaries.py --worker fwd11_bwd9_grid
grep -q 'failures=0$' "$A/fixed.log"
if grep -Eq '^\[(FAILED|KNOWN)\]' "$A/fixed.log"; then exit 1; fi
if [[ ${MODEL:-1} == 1 ]]; then
    run_case layer "$A/layer.py" compile
    run_case model "$A/model.py"
fi
run_case ref8k "$A/ref8k.py"
echo "DONE $A"

