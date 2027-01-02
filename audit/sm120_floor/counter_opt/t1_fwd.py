import re
i=text.index('__device__ __forceinline__ void tma_load_3d')
j=text.index('\n}',i)+2
text=text[:j]+r"""
__device__ __forceinline__ void tma_load_4d(uint32_t sa, const void* map, int h, int token, uint32_t mb) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                 :: "r"(sa), "l"(map), "r"(0), "r"(h), "r"(token), "r"(0), "r"(mb) : "memory");
}"""+text[j:]
for name in 'KV':
    i=text.index('                #pragma unroll\n                for (int ch = 0; ch < C::kChunks'+name+'; ++ch)')
    j=text.index(';',text.index('tma_load_3d',i))+1
    text=text[:i]+f'                tma_load_4d(cvta_shared({name}s), tm{name.lower()}, kvh, kvb + kvtile, full{name}(s));'+text[j:]
i=text.index("inline CUtensorMap fwd_make_kv_tensormap")
j=text.index("\ntemplate <",i)
s=text[i:j]
s=s.replace('dims[3]    = {static_cast<cuuint64_t>(dim),','dims[4]    = {64,').replace('static_cast<cuuint64_t>(t.size(0))};','static_cast<cuuint64_t>(t.size(0)), static_cast<cuuint64_t>(dim / 64)};')
s=s.replace('strides[2]', 'strides[3]').replace('num_heads * dim) * 2};','num_heads * dim) * 2, 128};').replace('box[3]', 'box[4]').replace('static_cast<cuuint32_t>(box_rows)};', 'static_cast<cuuint32_t>(box_rows), static_cast<cuuint32_t>(dim / 64)};')
s=s.replace('estr[3]    = {1, 1, 1}', 'estr[4]    = {1, 1, 1, 1}').replace('BFLOAT16, 3,', 'BFLOAT16, 4,')
assert 'estr[4]' in s and 'dims[4]' in s
text=text[:i]+s+text[j:]
