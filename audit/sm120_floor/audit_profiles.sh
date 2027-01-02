#!/usr/bin/env bash
# Ubuntu WSL, from FlashMLA. Each profile is an independent Python process.
set -euo pipefail
out=${1:?fresh directory for logs}
set +u
source env_sm120.sh
set -u
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1
R="$FMLA_ROOT/audit/sm120_floor"
J="$HOME/fmla_floor_870f366"
for key in "${!FLASH_MLA_SM120_@}"; do unset "$key"; done
mkdir -p "$out"
status=0
probe() {
    local tag="$1" rc=0
    shift
    local log="$out/audit_$tag.txt"
    # Keep host samples separate so concurrent writes cannot interrupt probe output.
    systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        "$PY" -u "$R/guard.py" bash -c 'log=$1; shift; exec env "$@" > "$log" 2>&1' \
        bash "$log" "$@" > "$out/guard_$tag.txt" 2>&1 || rc=$?
    if ! grep -qs '^FAILED CHECKS' "$log"; then
        tail -n 12 "$out/guard_$tag.txt" "$log" || true
        exit 2
    fi
    grep -E '^(FAIL|PASS FP64)' "$log"
    if ((rc)); then status=1; fi
}
probes=("$PY" -u "$R/main_audit_probes.py")
probe installed PYTHONPATH="$FMLA_ROOT" FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 FLASH_MLA_SM120_VARLEN_GRID=1 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 \
    "${probes[@]}" --default --sentinels
probe default PYTHONPATH="$J/v14" "${probes[@]}" --default --sentinels
probe forced PYTHONPATH="$J/v14" FLASH_MLA_SM120_FWD_MMA=0 FLASH_MLA_SM120_BWD_MMA=0 FLASH_MLA_SM120_FUSED_FWD=0 FLASH_MLA_SM120_FUSED_MLA_BWD=0 \
    "${probes[@]}" --default
probe split PYTHONPATH="$J/v14" FLASH_MLA_SM120_FWD_MMA_CFG=0 FLASH_MLA_SM120_BWD_MMA_CFG=0 \
    "${probes[@]}" --default
probe configured PYTHONPATH="$J/v14" FLASH_MLA_SM120_DENSE_DECODE_CFG=4 FLASH_MLA_SM120_SPARSE_FWD_CFG=4 FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=8 FLASH_MLA_SM120_SPARSE_BWD_CFG=2 FLASH_MLA_SM120_SPARSE_DECODE_CFG=4 \
    "${probes[@]}" --sentinels
exit "$status"
