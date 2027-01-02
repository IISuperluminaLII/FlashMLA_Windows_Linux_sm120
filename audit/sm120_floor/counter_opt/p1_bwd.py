"""V14 experiment. Constant-time per-document offsets for CFG9 dQ workspaces."""
def change(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


marker = 'template <int DQK, int DVO, bool kCausal, int kAddr = 0,'
change(marker, """// For a document with length L the prefix floor((cu[b]+b*(BM-1))/BM)
// grows by at least floor((L+BM-1)/BM) tiles. A fixed ceil(max_sq/BM)
// pitch also fits each document. Select one formula for the entire call
// from the smaller closed-form allocation bound. No scan or host read.
template<int BM>
__device__ __forceinline__ int64_t dq_doc_base(int b, int q0, int pitch_tiles) {
    static_assert(BM > 0 && (BM & (BM-1)) == 0);
    return pitch_tiles ? int64_t(b) * pitch_tiles * BM
                       : ((int64_t(q0) + int64_t(b) * (BM-1)) & -int64_t(BM));
}

""" + marker)

# Carry the pitch through the TMA wrapper. Other variants still use the old layout.
change("bool HeadFirst = false>\n__device__ __forceinline__ void fmha_bwd_mma_dkdv_cfg4_body",
       "bool HeadFirst = false, bool FixedBase = false>\n__device__ __forceinline__ void fmha_bwd_mma_dkdv_cfg4_body")
change("int4 kv_strides = {}) {", "int4 kv_strides = {}, int pitch_tiles = 0) {")
change("int4 kv_strides) {", "int4 kv_strides, int pitch_tiles) {")
change("Native, Direct, HeadFirst>(", "Native, Direct, HeadFirst, (kCfg == 9)>(")
change("dq_direct, kv_strides);", "dq_direct, kv_strides, pitch_tiles);")
change("[[maybe_unused]] int rbase6 = 0;",
       "[[maybe_unused]] std::conditional_t<FixedBase && !Direct && !HeadFirst, int64_t, int> rbase6 = 0;")
change("else if constexpr (HeadFirst) rbase6 = q0;",
       """else if constexpr (HeadFirst) rbase6 = q0;
    else if constexpr (FixedBase) rbase6 = dq_doc_base<BM>(b, q0, pitch_tiles);""")

# Generic conversion covers width 128 and 192 when dq is not 16-byte aligned.
change("template <int DQK, int BM, bool kV4 = false>\n__global__ void fmha_bwd_mma_dq_unscramble_kernel",
       "template <int DQK, int BM, bool kV4 = false, bool FixedBase = false>\n__global__ void fmha_bwd_mma_dq_unscramble_kernel")
change("""const int2* __restrict__ tile_map = nullptr) {
    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map, num_heads);
    if (vc.b < 0) return;   // unused entry of the tile-compacted grid
    const int b = vc.b, h = vc.h, mb = vc.x;""",
       """const int2* __restrict__ tile_map, int pitch_tiles) {
    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map, num_heads);
    if (vc.b < 0) return;   // unused entry of the tile-compacted grid
    const int b = vc.b, h = vc.h, mb = vc.x;""")
change("""    int rbase = 0;
    for (int bb = 0; bb < b; ++bb) rbase += ((cu_q[bb + 1] - cu_q[bb]) + BM - 1) / BM * BM;""",
       """    std::conditional_t<FixedBase, int64_t, int> rbase = 0;
    if constexpr (FixedBase) rbase = dq_doc_base<BM>(b, q0, pitch_tiles);
    else for (int bb = 0; bb < b; ++bb) rbase += ((cu_q[bb + 1] - cu_q[bb]) + BM - 1) / BM * BM;""")

# Aligned 192 conversion already runs exclusively for CFG9.
change("""const int2* __restrict__ map, bool direct) {
    // The KV pass""","""const int2* __restrict__ map, bool direct, int pitch_tiles) {
    // The KV pass""")
change("""    // Keep the original map index for the padded workspace layout.
    mma_fwd::VarlenCta vc;
    int64_t block;""","""    mma_fwd::VarlenCta vc;""")
change("        block = flat;\n", "")
change("""    if (!vc.compact) {
        int tile = vc.x;
        for (int b=0; b<vc.b; ++b) tile += (cu[b+1] - cu[b] + 31) / 32;
        block = (int64_t)tile * heads + vc.h;
    }
    const float* src = direct ? acc + (int64_t(start - BW_BN) * heads + vc.h * 32) * 192
                                 : acc + block * (32 * 192);""",
       """    const int64_t row = direct ? int64_t(start - BW_BN)
                               : dq_doc_base<32>(vc.b, start - vc.x * 32, pitch_tiles) + vc.x * 32;
    const float* src = acc + (row * heads + vc.h * 32) * 192;""")

# Zero exactly the padded tiles into which the main kernel will reduce.
change("template <int DQK, int BM>\n__global__ void fmha_bwd_mma_dq_zero_kernel",
       "template <int DQK, int BM, bool FixedBase>\n__global__ void fmha_bwd_mma_dq_zero_kernel")
change("""const int2* __restrict__ tile_map, bool direct) {
    // Forward-order q tiles already use the workspace's padded block order.""",
       """const int2* __restrict__ tile_map, bool direct, int pitch_tiles) {
    // Only legacy workspaces use the compact map index as the tile address.""")
change("""    float4* blk = reinterpret_cast<float4*>(acc + row * DQK);""",
       """    else if constexpr (FixedBase)
        row = (dq_doc_base<BM>(tile.x, cu_q[tile.x], pitch_tiles) + tile.y * BM) * num_heads
              + int(blockIdx.x % num_heads) * BM;
    float4* blk = reinterpret_cast<float4*>(acc + row * DQK);""")

# Derive a pitch from Q lengths alone. KV can use a different map and bound.
change("    bool direct = false;", "    bool direct = false;\n    int pitch_tiles = 0;")
change("        acc_elems = kCoalWs && !direct ?",
       """        if constexpr (kCfg == 9) {
            if (!direct && rows_uniform <= rows_total)
                pitch_tiles = int((int64_t(max_sq) + BM6 - 1) / BM6);
        }
        acc_elems = kCoalWs && !direct ?""")
change("fmha_bwd_mma_dq_zero_kernel<DQK, BM6><<<", "fmha_bwd_mma_dq_zero_kernel<DQK, BM6, (kCfg == 9)><<<")
change("dq_acc, cq, num_heads, umap, direct);", "dq_acc, cq, num_heads, umap, direct, pitch_tiles);")
change("int(v.stride(0)), int(v.stride(1))));", "int(v.stride(0)), int(v.stride(1))), pitch_tiles);")
change("cq, num_heads, umap, direct);", "cq, num_heads, umap, direct, pitch_tiles);")
change("fmha_bwd_mma_dq_unscramble_kernel<DQK, BM6, kV4Ws><<<",
       "fmha_bwd_mma_dq_unscramble_kernel<DQK, BM6, kV4Ws, (kCfg == 9)><<<")
change("cq, num_heads, umap);", "cq, num_heads, umap, pitch_tiles);")
