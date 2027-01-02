# S2 Trim only. Partial boxes retain original inter-chunk pitch and swizzle.
text=(base/'counter_opt/qopt1/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text()
def replace(a,b,expected=1):
    global text
    assert text.count(a)==expected,(a,text.count(a))
    text=text.replace(a,b)
replace('int QMode = 0>','int QMode = 0, bool Half = false>',2)
replace('Trim, Span, QMode>(', 'Trim, Span, QMode, Half>(')
replace('int q_head_stride = 0) {   // varlen tile-compacted grid','int q_head_stride = 0, const CUtensorMap *mk=nullptr, const CUtensorMap *mv=nullptr) {   // varlen tile-compacted grid')
replace('    const __grid_constant__ CUtensorMap tmv,','''    const __grid_constant__ CUtensorMap tmv,
    const __grid_constant__ CUtensorMap kh,
    const __grid_constant__ CUtensorMap vh,''')
replace('        q_token_stride, q_head_stride);','        q_token_stride, q_head_stride, &kh, &vh);')
for op in 'kv':
    name=op.upper()
    replace('auto issue_'+op+' = [&, tm'+op+']','auto issue_'+op+' = [&, tm'+op+', m'+op+']')
    replace(f'mbar_arrive_expect_tx(full{name}(s), C::kChunks{name} * C::kBoxBytes);',f'''const bool partial = Trim && Half && skv - kvtile <= 64;
                const CUtensorMap* map = partial ? m{op} : tm{op};
                mbar_arrive_expect_tx(full{name}(s), C::kChunks{name} * C::kBoxBytes >> int(partial));''')
    replace(f'{name}s + ch * C::kChunkElems), tm{op}, ch * 64',f'{name}s + ch * C::kChunkElems), map, ch * 64')
replace('            tmk, tmv,','            tmk, tmv, kh, vh,')
i=text.index('        if constexpr (kCfg == 11 && kCausal && DQK == 192) {', text.index('                    // Visit all Q tiles'))
j=text.index('        C10_CUDA_CHECK(cudaFuncSetAttribute(kern10,',i)
text=text[:i]+'''        CUtensorMap kh = tmk, vh = tmv;
        if constexpr (kCfg == 11 && kCausal && DQK == 192) {
            if (tile_map && num_heads == kv_heads) {
                kh = fwd_make_kv_tensormap(k,DQK,kv_heads,64);
                vh = fwd_make_kv_tensormap(v,DVO,kv_heads,64);
                const char* a = std::getenv("PROBE_F");
                int mode = a ? std::atoi(a) : 0;
'''+''.join(f'''                if (mode=={m+10}) kern10=fmha_fwd_mma_tma_kernel<DQK,DVO,true,11,false,false,true,0,{m},true>;
''' for m in [0,1,2,4])+'''            }
        }
'''+text[j:]
