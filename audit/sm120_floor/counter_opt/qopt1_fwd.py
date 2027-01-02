# Private probe. Preserve S2 arithmetic and tile order. Use a separate mode per Q load.
text=(base/'counter_opt/s2/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text()
assert text.count('int Span = 0>')==2
text=text.replace('int Span = 0>', 'int Span = 0, int QMode = 0>')
text=text.replace('Group, Gqa, Trim, Span>(', 'Group, Gqa, Trim, Span, QMode>(')
i=text.index('        for (int i = tid; i < qrows * vec;',text.index('// Stage Q.'))
j=text.index('    }\n    __syncthreads();   // Q staged',i)
text=text[:i]+r"""        if constexpr (QMode == 0) {
"""+text[i:j]+r"""        } else {
            auto copyq = [&](int r,int c) {
                const __nv_bfloat16* src = q + int64_t(q0 + qtile + r) * stride_token + h * stride_head + c;
                const uint32_t dst = cvta_shared(Qs + swz(r,c,DQK));
                if constexpr (QMode == 3)
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
                else
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            };
            if constexpr (QMode == 1) {
                for (int i=tid; i<qrows*vec; i+=kThreads) copyq(i/vec, i%vec*8);
            } else if constexpr (QMode==4) {
                #pragma unroll
                for (int i=0;i<4;i++) {
                    const int r = (tid>>3)+i*32;
                    if (r<qrows) {
                        #pragma unroll
                        for (int j=0;j<3;j++) copyq(r,(tid&7)*8+j*64);
                    }
                }
            } else {
                #pragma unroll
                for (int i=tid; i<BQ*vec; i+=kThreads)
                    if (i<qrows*vec) copyq(i/vec,i%vec*8);
            }
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
"""+text[j:]
i=text.index('        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,')
variants=[]
for m in (1,2,3,4):
    variants.append(f'''                if (mode == {m}) {{
                    if (tile_map) kern10 = fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,true,0,{m}>;
                    else if (num_heads % 32 == 0 && qblocks >= 16 && qblocks <= 65535)
                        kern10 = qblocks <= 32 ? fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,false,32,{m}>
                                               : fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,false,16,{m}>;
                    else if (num_heads >= 8 && (num_heads % 8 == 0 || qblocks < 16) && qblocks <= 65535 && (int64_t)num_heads*qblocks <= 0x7fffffffLL)
                        kern10 = fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,true,false,false,0,{m}>;
                }}
''')
text=text[:i]+"""        if constexpr (kCfg == 11 && kCausal && DQK == 192) {
            if (num_heads == kv_heads) {
                const char* a = std::getenv("PROBE_F");
                int mode = a ? std::atoi(a) : 0;
"""+''.join(variants)+"""            }
        }
"""+text[i:]
