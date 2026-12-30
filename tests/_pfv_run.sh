#!/usr/bin/env bash
# Packed-flash-varlen lane runner (one blocking call). The RTX PRO 6000 is selected ONLY by bench/_env.sh.
# Usage: bash tests/_pfv_run.sh <main|snap> <command...>     (cwd = that tree; snap puts it first on PYTHONPATH)
set -u
REPO=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM
source "$REPO/bench/_env.sh"
WHERE="$1"; shift
if [ "$WHERE" = snap ]; then
    SNAP="${PFV_SNAP:-$HOME/flashmla_snap_pfv}"
    cp "$REPO"/external/FlashMLA/tests/*.py "$SNAP/tests/" 2>/dev/null   # tests/benches follow the main tree
    cp "$REPO"/external/FlashMLA/flash_mla/*.py "$SNAP/flash_mla/" 2>/dev/null   # python interface too (no rebuild)
    cd "$SNAP"; export PYTHONPATH="$SNAP"
else
    cd "$REPO/external/FlashMLA"; unset PYTHONPATH
fi
export PY
"$PY" -c "import flash_mla.cuda_sm120 as e; print('[INFO] EXT_FROM', e.__file__)" 2>&1 | grep EXT_FROM
"$@"
echo "PFV_RUN_RC=$?"
