#!/usr/bin/env bash
# Run from the FlashMLA root in WSL. Preserve the installed control.
set -eo pipefail
source env_sm120.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
for k in "${!FLASH_MLA_SM120_@}"; do unset "$k"; done
export R="$FMLA_ROOT/audit/sm120_floor" ORIGINAL_MLA="$FMLA_ROOT"
export U="$R/counter_opt" J="$HOME/fmla_floor_870f366"
stage=${1:?private candidate}
export PYTHONPATH="$J/counter_opt/$stage"
out=${2:?fresh result directory}
mkdir -p "$out"
shift 2
guarded() {
    local label=$1
    shift
    printf '%s %s\n' "$(date -Is)" "$label"
    systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        "$PY" -u "$R/guard.py" bash -c 'log=$1; shift; exec "$@" > "$log" 2>&1' \
        bash "$out/$label.txt" "$@" > "$out/${label}_memory.txt" 2>&1 || {
        tail -n 8 "$out/$label.txt" "$out/${label}_memory.txt" |cut -c1-180
        return 1
    }
    tail -n 1 "$out/$label.txt" | cut -c1-135
}
for phase in "$@"; do
    case "$phase" in
        events) guarded events env PYTHONPYCACHEPREFIX="$PYTHONPATH/events-cache" "$PY" -u "$U/model_events.py" ;;
        defaults) guarded defaults "$PY" -u tests/sm120_tier_defaults.py ;;
        shared) guarded shared "$PY" -u "$U/check_paths.py" --shared ;;
        uniform_repeat)
            guarded uniform_repeat "$PY" -u "$R/uniform_forward.py"
            "$PY" "$R/uniform_summary.py" "$out/uniform_repeat.txt" > "$out/uniform_summary.txt" ;;
        short_control)
            guarded short env SHAPES=short "$PY" -u "$U/bench.py" fb 9364 31 0 ref_repeat new_repeat
            "$PY" "$U/short_control.py" "$out/short.txt" > "$out/short_control.txt" ;;
        backward|prep)
            runs=(1931 5501)
            layout=full mode=b rounds=21
            if [[ $phase == prep ]]; then
                runs=(1973 7654 4441 2173 5273)
                layout=prep mode=fb rounds=31
            fi
            for seed in "${runs[@]}"; do
                guarded "$phase$seed" env SHAPES="$layout" "$PY" -u "$U/bench.py" "$mode" "$seed" "$rounds" 0
                "$PY" "$U/stats.py" "$out/$phase$seed.txt" > "$out/${phase}${seed}_stats.txt"
            done ;;
        paths) guarded paths "$PY" -u "$U/check_paths.py"
               guarded dense_fp64 "$PY" -u "$R/main_audit_probes.py" --default ;;
        trial|confirm|gaps|gaps2|widegrid|forward)
            typeset -A seeds=([trial]=570 [confirm]=9481 [gaps]=357 [gaps2]=7217 [widegrid]=7422 [forward]=285)
            layout=full
            mode=fb
            [[ $phase == gaps* ]] && layout=gaps
            [[ $phase == widegrid ]] && layout=wide && mode=f
            [[ $phase == forward ]] && mode=f
            guarded "$phase" env SHAPES="$layout" "$PY" -u "$U/bench.py" "$mode" "${seeds[$phase]}" 21 0
            "$PY" "$U/stats.py" "$out/$phase.txt" > "$out/${phase}_stats.txt" ;;
        offsets) guarded offsets "$PY" -u "$R/offsets.py" ;;
        sass) guarded sass "$PY" -u "$R/sass.py" "$J/v14" "$PYTHONPATH" ;;
        checks|hazards|sanitizers|bench|rotate|wide|model|author|other|layer|full)
            guarded "${phase}_driver" bash "$R/validate.sh" "$PYTHONPATH" "$out" "$phase"
            if [[ $phase == bench ]]; then "$PY" "$R/summarize.py" "$out" > "$out/summary.txt"; fi ;;
        verify) "$PY" "$R/verify.py" "$out" | tee "$out/verified.txt" ;;
        *) echo "Unknown phase $phase"; exit 2 ;;
    esac
done
