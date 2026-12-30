#!/usr/bin/env bash
# Packed-flash-varlen lane: the extension's gates against the MAIN-tree .so (the one the env imports) after the
# rebuild: fixed-boundary gates on every 192/128 dispatcher tier (grid off/on), accuracy-44 + adversarial-126 at the
# default env, at {fwd 11, bwd 9} and at {11, 9} + VARLEN_GRID=1, bwd identity (NEW_CFG=9), CFG=9 tail + liveness.
# One command; exits when the last step ends.
set -u
REPO=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM
source "$REPO/bench/_env.sh"
cd "$REPO/external/FlashMLA"; unset PYTHONPATH
"$PY" -c "import flash_mla.cuda_sm120 as e; print('EXT_FROM', e.__file__)" 2>&1 | grep EXT_FROM
echo "=== fixed boundaries, all tiers ($(date +%H:%M:%S))"
"$PY" tests/test_varlen_fixed_boundaries.py 2>&1 | grep -E '^\[(FAILED|TIER|RESULT)\]|^PASSED|^FAILED|K=1024'
"$PY" tests/test_accuracy_vs_sdpa.py 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  accuracy-44 default env: /'
"$PY" tests/test_adversarial_accuracy.py 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  adversarial-126 default env: /'
export FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
"$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 tail+liveness: /'
FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" tests/test_bwd_cfg4_dkdv_identity.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 identity: /'
for G in 0 1; do
  export FLASH_MLA_SM120_VARLEN_GRID=$G
  FLASH_MLA_SM120_BWD_MMA_CFG=9 "$PY" tests/test_accuracy_vs_sdpa.py 2>&1 | grep -E '^\[RESULT\]' | sed "s/^/  accuracy-44 {11, 9} grid=$G: /"
  FLASH_MLA_SM120_BWD_MMA_CFG=9 "$PY" tests/test_adversarial_accuracy.py 2>&1 | grep -E '^\[RESULT\]' | sed "s/^/  adversarial-126 {11, 9} grid=$G: /"
done
FLASH_MLA_SM120_VARLEN_GRID=1 FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" tests/test_bwd_cfg4_dkdv_identity.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 identity grid=1: /'
FLASH_MLA_SM120_VARLEN_GRID=1 "$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 tail+liveness grid=1: /'
echo "GATES_MAIN_DONE ($(date +%H:%M:%S))"
