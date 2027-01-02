# Fold the two tested launch layouts into the existing automatic scheduler.
text=(base/'counter_opt/f3/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text()
i=text.index('            if (tile_map && num_heads == kv_heads)\n')
j=text.index('        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,',i)
text=text[:i]+"""            if (num_heads == kv_heads) {
                smem = WsCfg<DQK, DVO, kRung>::kOverlapOff + 64;
                if (tile_map) {
                    kern10 = fmha_fwd_mma_tma_kernel<DQK, DVO, true, 11, false, false, true>;
                } else if (num_heads % 32 == 0 && qblocks >= 16 && qblocks <= 65535) {
                    // Visit all Q tiles for a group of heads before advancing.
                    // Halve the group for longer contexts to bound the K/V working set.
                    const int span = qblocks <= 32 ? 32 : 16;
                    grid = dim3(qblocks * span, num_heads / span, batch);
                    kern10 = span == 32
                        ? fmha_fwd_mma_tma_kernel<DQK, DVO, true, 11, false, false, false, 32>
                        : fmha_fwd_mma_tma_kernel<DQK, DVO, true, 11, false, false, false, 16>;
                }
            }
        }
"""+text[j:]
text=text.replace('    // The K/V ring aliases the dead Q staging. Rung 10 rounds its base up to 1024 B at runtime\n    // (SWIZZLE_128B); the slack is part of kMbarOff so the mbarriers never overlap the ring.',"""    // Align the TMA ring for SWIZZLE_128B. On the overlapped path only V
    // aliases Q, and its transfer starts after the last Q read.""")
text=text.replace('    // K and Q occupy disjoint regions until all warps have read Q.', '    // Stage Q. On the overlapped path the first K transfer is already in flight.')
text=text.replace('        if constexpr (Trim) {\n            if (need_mask)', '        if constexpr (Trim) {\n            // The tail and causal diagonal both bound the last visible column.\n            if (need_mask)')
text=text.replace('            if ((!Trim || nb != 0)', '            // The packed accumulator is still zero on the first tile.\n            if ((!Trim || nb != 0)')
text=text.replace('col+1 > last_', 'col + 1 > last_')
assert 'PROBE' not in text
