#!/usr/bin/env bash
# Run from the root of the WSL checkout. One trial per invocation.
set -eo pipefail
source env_sm120.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
for k in "${!FLASH_MLA_SM120_@}"; do unset "$k"; done
export R="$FMLA_ROOT/audit/sm120_floor" P="$HOME/fmla_floor_870f366/counter_opt"
export PYTHONPATH="$P/s2"
prefix=${1:?output prefix}
shift
mkdir -p "$(dirname "$prefix")"
metrics=lts__t_sector_hit_rate.pct,lts__t_sector_op_read_hit_rate.pct,lts__t_bytes.sum,lts__t_bytes.sum.per_second,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_tensor.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warps_active.sum,smsp__warps_issue_stalled_long_scoreboard.sum
systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 "$PY" -u "$R/guard.py" \
    bash -c 'out=$1; shift; exec "$@" > "$out" 2>&1' bash "$prefix.txt" timeout 240s ncu \
    --replay-mode application --clock-control none --cache-control none --devices 0 --profile-from-start off \
    --kernel-name 'regex:.*fmha_fwd_mma_tma_kernel.*' --metrics "$metrics" --csv --print-units base --page raw --log-file "$prefix.csv" \
    "$PY" -u "$R/counter_opt/cache_research/measure_counters.py" "$@" > "${prefix}_memory.txt" 2>&1 || {
       tail -9 "$prefix.txt" | cut -c1-182
       tail -5 "$prefix.csv" | cut -c1-182
       exit 1
    }
grep -q '^DONE' "$prefix.txt"
echo "Captured $prefix"
