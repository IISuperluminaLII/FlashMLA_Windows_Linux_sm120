#!/usr/bin/env bash
# Run one private build at a time, with the existing extension as the paired control.
set -eo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
D="$R/../sm120_author_870f366"
cd "$R/../.."
source env_sm120.sh
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
for key in "${!FLASH_MLA_SM120_@}"; do unset "$key"; done
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=4
export ORIGINAL_MLA="${ORIGINAL_MLA:-$FMLA_ROOT}"
export PYTHONPATH="${1:?Give the directory containing the private flash_mla build}"
out="${2:?Give an output directory}"
author="${AUTHOR_TESTS:-$HOME/fmla_author_870f366}"
mkdir -p "$out"
tmp=$(mktemp -d "$HOME/fmla-check.XXXXXXXX")
echo "Testing $PYTHONPATH with logs in $out"
check_resources() {
    local avail used
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    printf '%s %s WSL_available_MiB=%s device_used_MiB=%s\n' "$(date -Is)" "$1" "$avail" "$used" | tee -a "$out/resources.txt"
    [[ "$avail" -ge 16384 && "$used" -le 200 ]] || { echo "Insufficient headroom or GPU in use"; exit 2; }
}
run_test() {
    local name=$1
    shift
    check_resources "$name"
    "$@" > "$out/$name.txt" 2>&1 || { tail -8 "$out/$name.txt" | cut -c1-200; return 1; }
    tail -1 "$out/$name.txt" | cut -c1-166
}
timed_test() (
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,power.draw,power.limit,clocks.current.sm,utilization.gpu,temperature.gpu --format=csv,nounits -lms 200 > "$out/${1}_power.csv" &
    mon=$!
    trap 'kill "$mon" 2>/dev/null || true' EXIT
    run_test "$@"
)
case "${3:-all}" in
hardware)
    for probe in device optin; do
        "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120 "$D/$probe.cu" -o "$tmp/$probe"
        run_test "$probe" "$tmp/$probe"
    done
    for probe in mma_ilp_map power_mix; do
        "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_120 "tests/_probe_$probe.cu" -o "$tmp/$probe"
        timed_test "$probe" "$tmp/$probe"
    done
    timed_test calibration "$PY" -u "$R/calibrate.py" ;;
esac
case "${3:-all}" in
checks|all)
    run_test limits "$PY" -u tests/sm120_dense_limits.py
    run_test limits_legacy env FLASH_MLA_SM120_FWD_MMA_CFG=0 FLASH_MLA_SM120_BWD_MMA_CFG=0 "$PY" -u tests/sm120_dense_limits.py
    run_test suite "$PY" -u tests/sm120_dense_regressions.py
    run_test green_views "$PY" -u tests/sm120_dense_regressions.py views
    run_test empty "$PY" -u "$R/empty.py"
    run_test isolated "$PY" -u "$R/isolate.py"
    run_test fixed "$PY" -u "$D/check_fixed.py"
    run_test grouped "$PY" -u "$D/grouped.py"
    run_test cross_control env PYTHONPATH="$ORIGINAL_MLA" FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_VARLEN_GRID=1 "$PY" -u "$D/cross.py" save "$tmp/cross"
    run_test cross "$PY" -u "$D/cross.py" compare "$tmp/cross"
    run_test default_worker "$PY" -u tests/test_varlen_fixed_boundaries.py --worker fwd11_bwd9_grid
    run_test fallback_worker env FLASH_MLA_SM120_FWD_MMA=0 FLASH_MLA_SM120_BWD_MMA=0 FLASH_MLA_SM120_FUSED_FWD=0 FLASH_MLA_SM120_FUSED_MLA_BWD=0 "$PY" -u tests/test_varlen_fixed_boundaries.py --worker aten_fallback
    for t in default_worker fallback_worker; do
        grep -q 'failures=0$' "$out/$t.txt"
        if grep -Eq '^\[(FAILED|KNOWN)\]' "$out/$t.txt"; then exit 1; fi
    done
    for t in test_accuracy_vs_sdpa test_adversarial_accuracy test_bwd_cfg9_tma_tail test_bwd_cfg4_dkdv_identity; do
        run_test "$t" env FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" -u "tests/$t.py"
        grep -Eq '^\[RESULT\].*, 0 failed' "$out/$t.txt"
    done ;;
esac
case "${3:-all}" in
other|all)
    # Invoke each test directly so the workstation UUID stays pinned.
    for t in _diag_sparse_decode _diag_sparse_decode_ext _diag_sparse_red _diag_sparse_bwd_redgreen _diag_dense_decode_perf; do
        run_test "$t" "$PY" -u "tests/$t.py"
        grep -Eq '^\[RESULT\].*, 0 failed' "$out/$t.txt"
    done
    for cfg in 5 6; do
        run_test "fp8_$cfg" env FLASH_MLA_SM120_SPARSE_DECODE_CFG="$cfg" "$PY" -u tests/test_sparse_decode_fp8mma.py quick
        grep -Eq '^\[RESULT\].*, 0 failed' "$out/fp8_$cfg.txt"
    done ;;
esac
case "${3:-all}" in
wide|all)
    timed_test wide "$PY" -u "$R/wide.py" "$ORIGINAL_MLA" ;;
esac
case "${3:-all}" in
rotate|all)
    timed_test rotating "$PY" -u "$R/rotating.py" ;;
esac
case "${3:-all}" in
bench|all)
    run_test memory "$PY" -u "$R/memory.py"
    run_test trace "$PY" -u "$R/profile_step.py" --trace
    timed_test automatic "$PY" -u "$D/automatic.py"
    timed_test repeat "$PY" -u "$D/automatic.py" ;;
esac
case "${3:-all}" in
model|layer|full|all)
    # Keep WSL's Python source inspection independent of host bytecode caches.
    export PYTHONPYCACHEPREFIX="$tmp/pycache"
    if [[ ${3:-all} != full ]]; then timed_test layer "$PY" -u "$D/layer.py" compile; fi
    if [[ ${3:-all} != layer ]]; then timed_test model "$PY" -u "$R/model.py"; fi ;;
esac
case "${3:-all}" in
author|all)
    cp "$author"/{lib,test_fmha_sm100}.py "$tmp/"
    ( cd "$tmp" && sha256sum -c - <<'HASHES'
6727dc8b2621cb5202a8b7df69d174b44fe72b7890def7965437c8e3fb145288  test_fmha_sm100.py
9a7607cec0ff55fe8ea7f88f27c87af8acb57637fcf53784b5a3291e44e1a47f  lib.py
HASHES
    )
    cp "$D"/{upstream,gqa,ref8k}.py "$tmp/"
    run_test author "$PY" -u "$tmp/upstream.py"
    run_test author_gqa "$PY" -u "$tmp/gqa.py" 4096 8192
    run_test ref8k "$PY" -u "$tmp/ref8k.py" ;;
esac
case "${3:-all}" in
hazards|all)
    # Track PyTorch initialization kernels too, including the prefix sum that writes cu_seqlens.
    run_test initcheck timeout 120s compute-sanitizer --tool initcheck --error-exitcode 91 --print-limit 10 "$PY" -u "$R/sanitize.py" --extended
    grep -q 'ERROR SUMMARY: 0 errors' "$out/initcheck.txt"
    run_test racecheck timeout 120s compute-sanitizer --tool racecheck --racecheck-num-workers 2 --print-limit 60 --error-exitcode 91 "$PY" -u "$R/sanitize.py" --extended
    grep -q 'RACECHECK SUMMARY: 0 hazards' "$out/racecheck.txt" ;;
esac
case "${3:-all}" in
sanitizers|all)
    for tool in memcheck synccheck; do
        run_test "$tool" timeout 120s compute-sanitizer --tool "$tool" --error-exitcode 91 "$PY" -u "$R/sanitize.py" --extended
        grep -q 'ERROR SUMMARY: 0 errors' "$out/$tool.txt"
    done ;;
esac
echo "Finished ${3:-all}"
