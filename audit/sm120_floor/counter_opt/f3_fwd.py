# Combine verified overlap with the packed mask simplification and wide grouping.
text=text.replace("bool Trim = false>", "bool Trim = false, int Span = 0>",2)
text=text.replace("Group, Gqa, Trim>(", "Group, Gqa, Trim, Span>(")
text=text.replace("    if constexpr (Group) {", """    if constexpr (Span > 0) {
        b = blockIdx.z;
        h = int(blockIdx.y) * Span + int(blockIdx.x) % Span;
        qb = int(gridDim.x) / Span - 1 - int(blockIdx.x) / Span;
    } else if constexpr (Group) {""",1)
text=text.replace("    static constexpr int kMbarOff = (kQBytes", """    // Causal CFG11 at width 192 stages Q after K so K can arrive during Q loads.
    // Once Q is in registers its region is reused by V. Reserve the larger extent.
    static constexpr int kOverlapOff = kRingSlack + kStageK * 2 + kQBytes;
    static constexpr int kMbarOff = (kQBytes""",1)
text=text.replace("    __nv_bfloat16* Qs = reinterpret_cast<__nv_bfloat16*>(smem_raw);   // prologue only\n","",1)
text=text.replace("    const uint32_t mbar = cvta_shared(smem_raw + C::kMbarOff);", """    constexpr bool overlap = kCausal && kRung == 11 && DQK == 192 && !Gqa && !kDiag && !kDiagTiming;
    static_assert(!overlap || (C::kOverlapOff >= C::kMbarOff && C::kOverlapOff + 64 <= 101376));
    __nv_bfloat16* Qs = overlap ? ring + C::kStageK : reinterpret_cast<__nv_bfloat16*>(smem_raw);
    const uint32_t mbar = cvta_shared(smem_raw + (overlap ? C::kOverlapOff : C::kMbarOff));""",1)
i=text.index("    // ---- prologue (all 256 threads)")
a=text.index("    if (tid == 0) {",i)
b=text.index("    __syncthreads();",a)
j=text.index("    int nb_max",b)
k=text.index("    if (issuer && nb_max > 0)",j)
l=text.index("    float Or[DN][4];",k)
text=text[:i]+text[j:k]+"""    // Thread zero initializes the barriers before the first TMA request.
"""+text[a:b]+"""    if constexpr (overlap) {
        if (issuer && nb_max > 0) issue_k(0);
    }
    // K and Q occupy disjoint regions until all warps have read Q.
"""+text[text.index("    {\n",i):a]+text[b:j]+"""    if (issuer && nb_max > 0) {
        if constexpr (!overlap) issue_k(0);
        issue_v(0);
    }
"""+text[l:]
i=text.index("        if (need_mask) {")
j=text.index("        uint32_t Pr[PKT][4];",i)
text=text[:i]+"""        if constexpr (Trim) {
            if (need_mask) {
                const int last_a = min(kvsz - 1, row_a - kvtile);
                const int last_b = min(kvsz - 1, row_b - kvtile);
                #pragma unroll
                for (int n = 0; n < NKV; ++n) {
                    const int col = n * MMA_N + (lane % 4) * 2;
                    if (col > last_a) Sr[n][0] = -INFINITY;
                    if (col+1 > last_a) Sr[n][1] = -INFINITY;
                    if (col > last_b) Sr[n][2] = -INFINITY;
                    if (col+1 > last_b) Sr[n][3] = -INFINITY;
                }
            }
        } else """+text[i:].lstrip()
text=text.replace("if (__any_sync(0xffffffff, up0 || up1))", "if ((!Trim || nb != 0) && __any_sync(0xffffffff, up0 || up1))",1)
text=text.replace("    const size_t smem = kWs ?", "    size_t smem = kWs ?",1)
target="        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,"
assert target in text
switch="""        if constexpr (kCfg == 11 && kCausal && DQK == 192) {
            if (num_heads == kv_heads) {
                smem = WsCfg<DQK,DVO,kRung>::kOverlapOff + 64;
                int trial = getenv("PROBE_F") ? atoi(getenv("PROBE_F")) : 0;
"""
for span in (8,16,32):
    switch+=f"""                if (!tile_map && trial == {span} && num_heads % {span} == 0) {{
                    grid = dim3(qblocks*{span},num_heads/{span},batch);
                    kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,false,{span}>;
                }}
"""
text=text.replace(target,switch+"            }\n        }\n"+target)
