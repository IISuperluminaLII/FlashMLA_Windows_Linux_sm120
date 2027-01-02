#!/usr/bin/env bash
# Run from WSL. Use an independent build so the installed binary stays available for A/B.
set -eo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$R/../.."
source env_sm120.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-8458a740-0aea-740f-c13c-18b24003ad3b
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=2 NVCC_THREADS=4 FLASH_MLA_SM120_FP8_MMA=1
export ORIGINAL_MLA="${ORIGINAL_MLA:-$FMLA_ROOT}"
run=$(mktemp -d "$HOME/fmla-replay.XXXXXXXX")
echo "Scratch path $run"
mkdir -p "$run"/{source,results}
guard() {
    systemd-run --quiet --user --scope -p MemoryMax=16G -p MemorySwapMax=0 "$PY" -u "$R/guard.py" "$@"
}
tar --exclude=csrc/cutlass --exclude='*.so*' --exclude='*.pyd' --exclude=__pycache__ \
    -cf - csrc setup.py flash_mla patches env_sm120.sh build_wsl_sm120.sh | tar -xf - -C "$run/source"
mkdir -p "$run/source/csrc/cutlass/tools/util"
cp -a csrc/cutlass/include "$run/source/csrc/cutlass/"
cp -a csrc/cutlass/tools/util/include "$run/source/csrc/cutlass/tools/util/"
(
    cd "$run/source"
    guard bash build_wsl_sm120.sh > "$run/build.txt" 2>&1 || { tail -15 "$run/build.txt"; exit 1; }
)
export PYTHONPATH="$run/source"
if (( $# == 0 )); then set -- checks offsets bench rotate wide model author sanitizers hazards other; fi
for phase in "$@"; do
    case "$phase" in
        offsets)
            guard "$PY" -u "$R/offsets.py" | tee "$run/results/offsets.txt" ;;
        checks|bench|rotate|wide|model|layer|full|author|sanitizers|hazards|other|hardware)
            guard bash "$R/validate.sh" "$run/source" "$run/results" "$phase" | tee "$run/results/${phase}_guard.txt" ;;
        *) echo "Unknown phase $phase"; exit 2 ;;
    esac
    if [[ $phase == bench ]]; then
        "$PY" "$R/summarize.py" "$run/results" | tee "$run/results/summary.txt"
    fi
done
echo "Results $run/results"
