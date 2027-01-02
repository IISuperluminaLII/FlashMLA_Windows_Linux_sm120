text = text.replace("bool HeadFirst = false>", "bool HeadFirst = false, int Trial = 0>", 2)
text = text.replace("Native, Direct, HeadFirst>(", "Native, Direct, HeadFirst, Trial>(")
i=text.index("                bool va0=", text.index("        tstamp(BWD_T_SDP);",text.index("auto tile5")))
j=text.index("                const float s0=",i)
text=text[:i]+"""                if constexpr ((Trial & 1) != 0) {
                    const int a = ra < m_size ? min(n_size, m_start + ra + coff - n_start + 1) : 0;
                    const int b = rb < m_size ? min(n_size, m_start + rb + coff - n_start + 1) : 0;
                    if (gca >= a) p0 = 0.f;
                    if (gcb >= a) p1 = 0.f;
                    if (gca >= b) p2 = 0.f;
                    if (gcb >= b) p3 = 0.f;
                } else {
"""+text[i:j]+"                }\n"+text[j:]
i=text.index("if constexpr (!kDiagNoB1) __syncthreads();")
text=text[:i]+text[i:].replace("if (n >= 1 && (!kTma || tid == 0)) bw_mbar_wait(empty_q(S ^ 1)", "if ((Trial & 2) == 0 && n >= 1 && (!kTma || tid == 0)) bw_mbar_wait(empty_q(S ^ 1)",1)
text=text.replace("""        __syncwarp();
        if (lane == 0) bw_mbar_arrive(empty_q(S));""","""        if constexpr ((Trial & 2) == 0) {
            __syncwarp();
            if (lane == 0) bw_mbar_arrive(empty_q(S));
        } else fence_proxy_async_shared();""",1)
needle="            } else if constexpr (kCoal && kOpt8) {"
assert text.count(needle)==1
text=text.replace(needle,"""            } else if constexpr (Trial == 4) {
                float* run = dq_acc + ((int64_t)(rbase6 + m_start) * num_heads + (int64_t)h * BM) * DQK
                           + (warp * 2 + mb) * 384 + lane * 4;
                if (ra < m_size) {
                    red_add_v4f32(run, dQp[mb][0][0], dQp[mb][0][1], dQp[mb][1][0], dQp[mb][1][1]);
                    red_add_v4f32(run+256, dQp[mb][2][0],dQp[mb][2][1],dQp[mb][2][2],dQp[mb][2][3]);
                }
                if (rb < m_size)
                    red_add_v4f32(run+128, dQp[mb][0][2], dQp[mb][0][3], dQp[mb][1][2], dQp[mb][1][3]);
"""+needle)
text=text.replace("__global__ void fmha_dq_store_192(", "template<bool Packed>\n__global__ void fmha_dq_store_192(")
a=text.index("    #pragma unroll",text.index("void fmha_dq_store_192("))
b=text.index("    __syncthreads();",a)
text=text[:a]+"""    if constexpr (Packed) {
        #pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
            const float4* p = reinterpret_cast<const float4*>(src) + (w*2+mb)*96+lane;
            const float4 a=p[0], b=p[32], d=p[64];
            const int r = mb * 16 + lane / 4;
            const int c = w * 12 + lane % 4;
            const int x = (r & 7) * 4;
            local[r*96 + (c ^ x)]       = __floats2bfloat162_rn(a.x, a.y);
            local[r*96 + ((c+4) ^ x)]   = __floats2bfloat162_rn(a.z, a.w);
            local[r*96 + ((c+8) ^ x)]   = __floats2bfloat162_rn(d.x, d.y);
            local[(r+8)*96 + (c ^ x)]       = __floats2bfloat162_rn(b.x, b.y);
            local[(r+8)*96 + ((c+4) ^ x)]   = __floats2bfloat162_rn(b.z, b.w);
            local[(r+8)*96 + ((c+8) ^ x)]   = __floats2bfloat162_rn(d.z, d.w);
        }
    } else {
"""+text[a:b]+"    }\n"+text[b:]
text=text.replace("    const bool native = (kCfg == 9)", """    int trial = getenv("PROBE_B") ? atoi(getenv("PROBE_B")) : 0;
    const bool native = (kCfg == 9)""")
needle='    if (umap != nullptr) {'
i=text.index('        if (umap != nullptr) {',text.index('void launch_fmha_bwd_mma('))
a=text.index('    auto delta = at::empty(',i)
b=text.index('    tmark(2);',a)
code=text[a:b].replace('    {\n        const int n_th','    auto compute_delta = [&]() {\n        const int n_th').rstrip()+';\n'
text=text[:a]+'    if (trial != 5) compute_delta();\n'+text[b:]
text=text[:i]+'        if (trial == 5) compute_delta();\n'+text[i:]
i=text.index('    float* dq_acc = nullptr;',text.index('void launch_fmha_bwd_mma('))
text=text[:i]+code+text[i:]
needle="            C10_CUDA_CHECK(cudaFuncSetAttribute(kern,"
i=text.index(needle,text.index('auto kern = fmha_bwd_mma_dkdv_tma_kernel'))
switch="""            if constexpr (kCfg == 9 && kCausal && DQK == 192) {
                if (native) {
"""
for trial in range(1,5):
    switch+=f"""                if (trial == {trial}) {{
                    if (direct) kern = fmha_bwd_mma_dkdv_tma_kernel<192,128,true,9,true,true,false,{trial}>;
                    else if (kern == fmha_bwd_mma_dkdv_tma_kernel<192,128,true,9,true,false,true>)
                        kern = fmha_bwd_mma_dkdv_tma_kernel<192,128,true,9,true,false,true,{trial}>;
                    else kern = fmha_bwd_mma_dkdv_tma_kernel<192,128,true,9,true,false,false,{trial}>;
                }}
"""
text=text[:i]+switch+"                }\n            }\n"+text[i:]
text=text.replace('            fmha_dq_store_192<<<grid','''            auto store = trial == 4 && native && kCausal ? fmha_dq_store_192<true> : fmha_dq_store_192<false>;
            store<<<grid''')
