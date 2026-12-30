#!/usr/bin/env bash
# Main-tree rebuild (fp8 tensor-math opt-in kept ON, as the main .so was built) with the backward CFG=9 rung,
# then smoke against the MAIN tree's .so: CFG=9 gates (tail isolation + liveness, identity vs CFG=2 + fp32
# reference), the 44-case accuracy suite at the default env and at {fwd 11, bwd 9}, and the fp8 cert quick pass.
# One foreground-or-harness-background command; exits when the last step ends.
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
cd "$MAIN"
source "$MAIN/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export FLASH_MLA_SM120_FP8_MMA=1
nvidia-smi -i 0 --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
echo "=== main-tree build ($(date +%H:%M:%S))"
bash "$MAIN/build_wsl_sm120.sh" > "$MAIN/build_main_bwd9_inner.log" 2>&1; RC=$?
grep -E ' error|error:|BUILD_STALE' "$MAIN/build_main_bwd9_inner.log" | grep -v FutureWarning | head -10; tail -n 3 "$MAIN/build_main_bwd9_inner.log"
echo "MAIN_BUILD_RC=$RC ($(date +%H:%M:%S))"
if [ "$RC" -ne 0 ]; then echo "MAIN_BUILD_FAILED"; exit 1; fi
unset PYTHONPATH
"$PY" -c "import flash_mla.cuda_sm120 as e; print('EXT_FROM', e.__file__, 'fp8_mma=', e.__sm120_fp8_mma__)" 2>&1 | grep EXT_FROM
"$PY" tests/test_accuracy_vs_sdpa.py 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  accuracy-44 default env (main): /'
export FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
"$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 tail+liveness (main): /'
FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" tests/test_bwd_cfg4_dkdv_identity.py 2>&1 | grep -E '^\[RESULT\]|FAILED' | sed 's/^/  cfg9 identity (main): /'
FLASH_MLA_SM120_BWD_MMA_CFG=9 "$PY" tests/test_accuracy_vs_sdpa.py 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  accuracy-44 {fwd 11, bwd 9} (main): /'
FLASH_MLA_SM120_BWD_MMA_CFG=9 "$PY" tests/test_adversarial_accuracy.py 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  adversarial-126 {fwd 11, bwd 9} (main): /'
unset FLASH_MLA_SM120_FWD_MMA FLASH_MLA_SM120_BWD_MMA FLASH_MLA_SM120_FWD_MMA_CFG
( cd "$MAIN/tests" && FLASH_MLA_SM120_SPARSE_DECODE_CFG=6 "$PY" test_sparse_decode_fp8mma.py quick 2>&1 | grep -E '^\[RESULT\]' | sed 's/^/  fp8 cert cfg=6 (main): /' )
echo "MAIN_SMOKE_DONE ($(date +%H:%M:%S))"
