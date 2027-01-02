text=(base/'counter_opt/p1/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh').read_text()
import re
needle=r'#pragma unroll\n +for \(int ch = 0; ch < D(?:QK|VO) / 64; \+\+ch\)\n +mma_fwd::tma_load_3d\(cvta_shared\((\w+) \+ ch \* \(BM \* 64\)\), (\w+), ch \* 64, h, q0 \+ m0, (\w+(?:\(s\))?)\);'
text,n=re.subn(needle,r'tma_load_tile(cvta_shared(\1), \2, h, q0 + m0, \3);',text)
assert n==3,n

i=text.index('// ---- Preprocess:')
text=text[:i]+r"""// TMA lays out one tile as [dim/64][rows][64] BF16. The outer coordinate
// advances 128 bytes in global memory, combining the previous per-chunk
// requests without changing the swizzle or the mbarrier transaction count.
__device__ __forceinline__ void tma_load_tile(uint32_t sa, const CUtensorMap* map,
                                              int h, int token, uint32_t mb) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                 :: "r"(sa), "l"(map), "r"(0), "r"(h), "r"(token), "r"(0), "r"(mb) : "memory");
}

inline CUtensorMap make_bwd_tensormap(const at::Tensor& t, int dim, int heads, int rows) {
    alignas(64) CUtensorMap map;
    const cuuint64_t dims[] = {64, cuuint64_t(heads), cuuint64_t(t.size(0)), cuuint64_t(dim / 64)};
    const cuuint64_t strides[] = {2 * cuuint64_t(heads > 1 ? t.stride(1) : dim),
                                  2 * cuuint64_t(t.size(0) > 1 ? t.stride(0) : heads * dim), 128};
    const cuuint32_t box[] = {64, 1, cuuint32_t(rows), cuuint32_t(dim / 64)};
    const cuuint32_t unit[] = {1, 1, 1, 1};
    const auto encode = mma_fwd::fwd_tensormap_encoder();
    TORCH_CHECK(encode, "SM120 backward requires cuTensorMapEncodeTiled");
    const CUresult rc = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), dims, strides, box, unit,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "SM120 backward tensor map encoding failed, rc=", int(rc));
    return map;
}

"""+text[i:]
text=text.replace('mma_fwd::fwd_make_kv_tensormap(', 'make_bwd_tensormap(')
text=text.replace('Q / dO through rank-3 tensor maps (box = one BM-row tile x 64 cols)','Q and dO each use a single rank-4 box')
text=text.replace("    // CFG=9 (kTma): thread 0 alone issues one rank-3 tensor-map box {64 cols, head h, BM rows} per 64-column\n    // chunk into the chunk-major SWIZZLE_128B image", "    // CFG=9 (kTma): thread 0 issues one rank-4 box per tensor into the chunk-major\n    // SWIZZLE_128B image")
text=text.replace("    // The KV pass","    // The KV pass")
text=text.replace('    // FIXED-SIZE BOUNDARY TENSORS (2026-11-13): the layout is the cumulative tile-padded one (rbase6 = the prefix', '    // The workspace holds tile-padded documents. CFG9 computes bases directly. Earlier kernels use a prefix')
text=text.replace('    // Keep the original map index for the padded workspace layout.\n','')
assert 'PROBE' not in text
