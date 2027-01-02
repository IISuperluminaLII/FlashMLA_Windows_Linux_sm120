# Instrument S2 privately. Keep QK, softmax, PV, CTA mapping and backward identical.
text=(base/'counter_opt/s2/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text()
assert text.count('int Span = 0>')==2
text=text.replace('int Span = 0>','int Span = 0, int Policy = 0>')
text=text.replace('Group, Gqa, Trim, Span>(', 'Group, Gqa, Trim, Span, Policy>(')
i=text.index('// XOR swizzle for bank-conflict-free')
text=text[:i]+r"""
template<int Policy>
__device__ __forceinline__ void kv_load_test(uint32_t sa, const void* tmap, int c0, int c1, int c2, uint32_t mbar) {
    if constexpr (Policy & 1) {
        uint64_t policy;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
                     "[%0], [%1, {%2, %3, %4}], [%5], %6;"
                     :: "r"(sa), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar), "l"(policy) : "memory");
    } else tma_load_3d(sa, tmap, c0, c1, c2, mbar);
}

"""+text[i:]
assert text.count('tma_load_3d(cvta_shared(')==2
text=text.replace('tma_load_3d(cvta_shared(', 'kv_load_test<Policy>(cvta_shared(')
i=text.index('    const int q0 = cu_q[b]',text.index('void fmha_fwd_ws_body'))
text=text[:i]+'''    if constexpr (Policy & 4) {
        if (threadIdx.x==0) {
            asm volatile("prefetch.tensormap [%0];"::"l"(tmk):"memory");
            asm volatile("prefetch.tensormap [%0];"::"l"(tmv):"memory");
        }
    }
'''+text[i:]
orig='            *reinterpret_cast<int4*>(Qs + swz(r, c, DQK)) = *reinterpret_cast<const int4*>(s);'
assert text.count(orig)>=1
text=text.replace(orig,'''            if constexpr (Policy & 2)
                *reinterpret_cast<int4*>(Qs + swz(r, c, DQK)) = __ldcs(reinterpret_cast<const int4*>(s));
            else
    '''+orig,1)
i=text.index('        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,')
body=''
for m in (1,2,3,4,7):
    body+=f'''                if (mode=={m}) {{
                    if (tile_map) kern10=fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,true,0,{m}>;
                    else if (num_heads % 32==0 && qblocks>=16 && qblocks<=65535)
                        kern10 = qblocks<=32 ? fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,false,32,{m}>
                                             : fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,false,16,{m}>;
                    else if (num_heads >= 8 && (num_heads % 8 == 0 || qblocks < 16) && qblocks <= 65535 && (int64_t)num_heads*qblocks <= 0x7fffffffLL)
                        kern10=fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,true,false,false,0,{m}>;
                }}
'''
text=text[:i]+'''        if constexpr (kCfg==11 && kCausal && DQK==192) {
            if (num_heads==kv_heads) {
                const char* a=std::getenv("PROBE_F");
                int mode=a ? std::atoi(a) : 0;
'''+body+'''            }
        }
'''+text[i:]
