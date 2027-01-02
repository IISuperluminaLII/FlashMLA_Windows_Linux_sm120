text = text.replace("bool Trim = false>", "bool Trim = false, int Trial = 0>", 2)
text = text.replace("Group, Gqa, Trim>(", "Group, Gqa, Trim, Trial>(")
text=text.replace("    if constexpr (Group) {", """    if constexpr (Trial > 0 && Trial <= 32) {
        b = blockIdx.z;
        h = int(blockIdx.y) * Trial + int(blockIdx.x) % Trial;
        qb = int(gridDim.x) / Trial - 1 - int(blockIdx.x) / Trial;
    } else if constexpr (Group) {""",1)
text=text.replace("    const uint32_t mbar = cvta_shared(smem_raw + C::kMbarOff);","""    constexpr bool first_k = Trial == 41, first_v = Trial == 42;
    constexpr int extra = first_k ? 16384 : 0;
    if constexpr(first_k) Qs=ring+C::kStageK;
    const uint32_t mbar = cvta_shared(smem_raw + (C::kMbarOff + extra));""",1)
i=text.index("    // ---- prologue (all 256 threads)")
a=text.index("    if (tid == 0) {",i)
b=text.index("    __syncthreads();",a)
j=text.index("    int nb_max",b)
k=text.index("    if (issuer && nb_max > 0)",j)
l=text.index("    float Or[DN][4];",k)
text=text[:i]+text[j:k]+"""    if constexpr (first_k || first_v) {
"""+text[a:b]+"""        if (issuer && nb_max > 0) {
            if constexpr(first_k) issue_k(0);
            else issue_v(0);
        }
    }
"""+text[i:a]+"""    if constexpr (!first_k && !first_v) {
"""+text[a:b]+"    }\n"+text[b:j]+"""    if (issuer && nb_max > 0) {
        if constexpr (!first_k) issue_k(0);
        if constexpr (!first_v) issue_v(0);
    }
"""+text[l:]
target="        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,"
switch="""        size_t launch_bytes = smem;
        if constexpr (kCfg == 11 && kCausal && DQK == 192) {
            if (num_heads == kv_heads) {
                int trial = getenv("PROBE_F") ? atoi(getenv("PROBE_F")) : 0;
"""
for trial in (2,4,8,16,32):
    switch+=f"""                if (!tile_map && trial == {trial} && num_heads % {trial} == 0) {{
                    grid = dim3(qblocks*{trial},num_heads/{trial},batch);
                    kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,false,{trial}>;
                }}
"""
for trial in (41,42):
    switch+=f"""                if (trial == {trial}) {{
                    if (trial == 41) launch_bytes += 16384;
                    if (tile_map)
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,true,{trial}>;
                    else if (kern10 == fmha_fwd_mma_tma_kernel<192,128,true,11,true>)
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,true,false,false,{trial}>;
                    else
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,false,{trial}>;
                }}
"""
i=text.index(target)
text=text[:i]+switch+"            }\n        }\n"+text[i:].replace("smem","launch_bytes",2)
