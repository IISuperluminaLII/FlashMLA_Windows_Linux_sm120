#!/usr/bin/env bash
# Final CFG=9 closed loop on the snapshot (already built from the pristine main sources): the standard backward
# ladder gates + benches + authors' bench at rungs 8 and 9, then the 150BLLM wiring test.
set -u
SNAP="$HOME/flashmla_snap"
cp /mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA/tests/_run_bwd_ladder.sh "$SNAP/tests/"
cd "$SNAP"; export PYTHONPATH="$SNAP"
FLASH_MLA_SM120_FWD_MMA_CFG=11 bash "$SNAP/tests/_run_bwd_ladder.sh" 8 9 2>&1 | grep -vE "FutureWarning|pynvml|^$" | cut -c1-200
source "$SNAP/env_sm120.sh"
cd /mnt/c/PyCharmProjectsSpaceConflict/150BLLM && "$PY" -m pytest tests/unit/test_flash_kernel_cfg_wiring.py -q 2>&1 | tail -2
echo FINAL9_DONE
