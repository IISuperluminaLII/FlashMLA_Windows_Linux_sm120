text = text.replace("bool Trim = false>", "bool Trim = false, int Trial = 0>", 2)
text = text.replace("Group, Gqa, Trim>(", "Group, Gqa, Trim, Trial>(")
i=text.index("        if (need_mask) {")
j=text.index("        uint32_t Pr[PKT][4];",i)
text=text[:i]+"""        uint32_t Pr[PKT][4];
        if (Trial < 3 || !Trim || visible > 0) {
        if constexpr (Trial >= 1) {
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
        } else """+text[i:j]+text[j+len("        uint32_t Pr[PKT][4];"):]
text=text.replace("if (__any_sync(0xffffffff, up0 || up1))", "if ((Trial < 2 || nb != 0) && __any_sync(0xffffffff, up0 || up1))",1)
text=text.replace("        tstamp(FWD_T_SOFTMAX);","        }\n        tstamp(FWD_T_SOFTMAX);",1)
target="        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,"
assert text.count(target)==1
switch="""        if constexpr (kCfg == 11 && kCausal && DQK == 192) {
            if (num_heads == kv_heads) {
                int trial = getenv("PROBE_F") ? atoi(getenv("PROBE_F")) : 0;
"""
for trial in range(1,5):
    group=trial==4
    switch+=f"""                if (trial == {trial}) {{
                    if (tile_map)
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,true,{trial}>;
                    else if (grid.x == num_heads && grid.y == qblocks && num_heads >= 8 && (num_heads % 8 == 0 || qblocks < 16))
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,true,false,{str(group).lower()},{trial}>;
                    else
                        kern10 = fmha_fwd_mma_tma_kernel<192,128,true,11,false,false,{str(group).lower()},{trial}>;
                }}
"""
text=text.replace(target,switch+"            }\n        }\n"+target)
