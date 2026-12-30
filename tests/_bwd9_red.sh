#!/usr/bin/env bash
# RED proof for tests/test_bwd_cfg9_tma_tail.py: the CFG=9 tail zero-fill arm disabled in the SNAPSHOT copy only
# -> the isolation cases must FAIL; then the pristine sources are rebuilt and both CFG=9 gates must pass.
set -u
MAIN=/mnt/c/PyCharmProjectsSpaceConflict/150BLLM/external/FlashMLA
SNAP="$HOME/flashmla_snap"
cd "$SNAP"; export PYTHONPATH="$SNAP"; source "$SNAP/env_sm120.sh"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FLASH_MLA_SM120_FWD_MMA=1 FLASH_MLA_SM120_BWD_MMA=1 FLASH_MLA_SM120_FWD_MMA_CFG=11
H="$SNAP/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh"
cp "$MAIN"/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh "$MAIN"/csrc/sm120/prefill/dense/fmha_cutlass_bwd_sm120.cu "$SNAP/csrc/sm120/prefill/dense/"
cp "$MAIN"/tests/test_bwd_cfg9_tma_tail.py "$MAIN"/tests/test_bwd_cfg4_dkdv_identity.py "$SNAP/tests/"
sed -i 's/^            if (m_size < BM) {$/            if (false \&\& m_size < BM) {/' "$H"
echo "mutated lines: $(grep -c 'if (false && m_size < BM)' "$H")"
bash "$SNAP/build_wsl_sm120.sh" > "$SNAP/build_red.log" 2>&1; echo "RED_BUILD_RC=$?"
echo "=== RED (tail zero-fill disabled): expect FAILED isolation cases"
"$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E "^\[(OK|FAILED|RESULT)\]" | cut -c1-200 | tail -20
cp "$MAIN"/csrc/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh "$SNAP/csrc/sm120/prefill/dense/"
bash "$SNAP/build_wsl_sm120.sh" > "$SNAP/build_9.log" 2>&1; echo "GREEN_BUILD_RC=$?"
echo "=== GREEN (pristine)"
"$PY" tests/test_bwd_cfg9_tma_tail.py 2>&1 | grep -E "RESULT|FAILED" | tail -4
FLASH_MLA_BWD_IDENTITY_NEW_CFG=9 "$PY" tests/test_bwd_cfg4_dkdv_identity.py 2>&1 | grep -E "FAILED|RESULT" | tail -4
echo RED_GREEN_DONE
