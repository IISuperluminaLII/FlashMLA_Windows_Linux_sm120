#!/usr/bin/env bash
# Run from the FlashMLA checkout. The user-supplied fixtures live in session_tools.
set -eo pipefail
source env_sm120.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export R="$FMLA_ROOT/audit/sm120_floor" ORIGINAL_MLA="$FMLA_ROOT"
export P="$HOME/fmla_floor_870f366/counter_opt" REF="$HOME/fmla_tony_18321a7"
export VAP="$FMLA_ROOT/../../tmp/session_tools" W="$R/counter_opt/cache_research"
export L=${1:?supply a fresh output directory}
export PYTHONPATH="$P/checked"
mkdir -p "$L"
for key in "${!FLASH_MLA_SM120_@}"; do unset "$key"; done
run() {
    local label=$1
    shift
    systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        "$PY" -u "$R/guard.py" bash -c 'out=$1; shift; exec "$@" > "$out" 2>&1' bash \
        "$L/checked_$label.txt" "$@" > "$L/checked_${label}_memory.txt" 2>&1 || {
            tail -6 "$L/checked_$label.txt" "$L/checked_${label}_memory.txt" |cut -c1-186
            return 1
        }
    echo "$label $(tail -1 "$L/checked_$label.txt" |cut -c1-160)"
}
shift
for phase in "$@"; do
    case "$phase" in
    dispatch) run default "$PY" -u tests/sm120_tier_defaults.py ;;
    tests)
        for tier in unset legacy; do
            if [[ "$tier" == legacy ]]; then
                export FLASH_MLA_SM120_FWD_MMA_CFG=0 FLASH_MLA_SM120_BWD_MMA_CFG=0
            fi
            run "${tier}_limits" "$PY" -u tests/sm120_dense_limits.py
            run "${tier}_suite" "$PY" -u tests/sm120_dense_regressions.py
            run "${tier}_layouts" "$PY" -u "$W/layouts.py"
            run "${tier}_fp64" "$PY" -u "$R/main_audit_probes.py" --default
        done
        unset FLASH_MLA_SM120_FWD_MMA_CFG FLASH_MLA_SM120_BWD_MMA_CFG ;;
    fixtures)
        for tier in unset legacy; do
            if [[ "$tier" == legacy ]]; then
                export FLASH_MLA_SM120_FWD_MMA_CFG=0 FLASH_MLA_SM120_BWD_MMA_CFG=0
            fi
            run "${tier}_fixture" "$PY" -u "$VAP/fmla_bitid.py" --label "$tier" --out "$L/checked_${tier}_fixture.json"
        done
        unset FLASH_MLA_SM120_FWD_MMA_CFG FLASH_MLA_SM120_BWD_MMA_CFG
        "$PY" "$W/compare.py" "$L" checked > "$L/checked_compare.txt" ;;
    author) run author bash "$R/validate.sh" "$P/checked" "$L/checked_author" author ;;
    training)
        export PYTHONPATH="$REF" FLASH_MLA_SM120_FWD_MMA_CFG=11 FLASH_MLA_SM120_BWD_MMA_CFG=9
        export FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_VARLEN_GRID=1
        run fixed "$PY" -u "$W/vapor.py" fixed installed branch checked
        cases=v_b2_t16384_docs,v_b2_t16384_short,v_b2_t16384_full,v_b8_t4096_docs,v_b2_t16384_peaky
        run timing "$PY" -u "$W/vapor.py" training 21 "$cases" installed branch checked
        run padding "$PY" -u "$W/vapor.py" training 31 padded512,padded4096,padded65536 branch checked
        run repeat "$PY" -u "$W/vapor.py" repeat 12 v_b2_t16384_docs,v_b2_t16384_short,v_b2_t16384_full,soak1858 installed branch checked
        for key in "${!FLASH_MLA_SM120_@}"; do unset "$key"; done
        export PYTHONPATH="$P/checked" ;;
    *) echo "Unknown phase $phase"; exit 2 ;;
    esac
done
