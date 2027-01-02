#!/usr/bin/env bash
# Run in Ubuntu WSL from the checkout with the paired extension paths used in this audit.
set -eo pipefail
source env_sm120.sh
export R="$FMLA_ROOT/audit/sm120_floor" J="$HOME/fmla_floor_870f366"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
export PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=2
for key in "${!FLASH_MLA_SM120_@}"; do unset "$key"; done
build=${1:?installed or private build path relative to J}
shape=${2:?uniform, mixed, unequal, short, scattered or pad}
out=${3:?output directory}
mkdir -p "$out"
if [[ $build == installed ]]; then
    export PYTHONPATH="$FMLA_ROOT"
    export FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9
    export FLASH_MLA_SM120_VARLEN_GRID=1 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1
else
    export PYTHONPATH="$J/$build"
fi
prefix="$out/${shape}_${build##*/}"
kernel_filter='regex:.*fmha_.*mma_.*tma_kernel.*'
count=2
if [[ ${4:-main} == step ]]; then
    [[ $shape == short || $shape == mixed ]] || exit 2
    kernel_filter='regex:.*fmha_.*(tma_kernel|delta_kernel|dq_zero_kernel|dq_store_192).*'
    count=5
fi
metrics=gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active,smsp__issue_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warps_active.sum,smsp__warps_issue_stalled_barrier.sum,smsp__warps_issue_stalled_long_scoreboard.sum,smsp__warps_issue_stalled_short_scoreboard.sum,smsp__warps_issue_stalled_wait.sum,smsp__warps_issue_stalled_math_pipe_throttle.sum,smsp__warps_issue_stalled_mio_throttle.sum,smsp__warps_issue_stalled_not_selected.sum,smsp__warps_issue_stalled_no_instruction.sum
systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 "$PY" -u "$R/guard.py" timeout 150s ncu \
    --clock-control none --cache-control none --profile-from-start off --devices 0 \
    --kernel-name "$kernel_filter" --launch-count "$count" --metrics "$metrics" \
    --csv --print-units base --page raw --log-file "$prefix.csv" \
    "$PY" -u "$R/counter_case.py" "$shape" > "$prefix.txt" 2>&1 || {
    tail -6 "$prefix.txt" | cut -c1-160
    tail -4 "$prefix.csv" | cut -c1-160
    exit 1
}
grep -q '^DONE' "$prefix.txt"
echo "Captured $shape $build"
grep -E '==ERROR|==WARNING|==PROF== Profiling' "$prefix.csv" |cut -c1-147 || :
