text=(base/'counter_opt/s1/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh').read_text()
(run/'sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').write_text((base/'counter_opt/s1/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text())
i=text.index('    auto delta = at::empty(',text.index('void launch_fmha_bwd_mma('))
j=text.index('    tmark(2);',i)
code="""    const int trial = getenv("PROBE_B") ? atoi(getenv("PROBE_B")) : 0;
"""+text[i:j].replace('    {\n        const int n_th','    auto compute_delta = [&]() {\n        const int n_th').replace('const int tpb = 256;', 'const int tpb = (trial & 2) ? 128 : (trial & 4) ? 512 : 256;').rstrip()+';\n'
text=text[:i]+'    if (!(trial & 1)) compute_delta();\n'+text[j:]
i=text.index('        if (umap != nullptr) {', text.index('void launch_fmha_bwd_mma('))
text=text[:i]+'        if (trial & 1) compute_delta();\n'+text[i:]
i=text.index('    float* dq_acc = nullptr;', text.index('void launch_fmha_bwd_mma('))
text=text[:i]+code+text[i:]
i=text.index('template <int DQK, int BM, bool FixedBase>')
j=text.index('// ---- Launchers',i)
part=text[i:j].replace("bool FixedBase>","bool FixedBase, bool Reverse = false>")
part=part.replace("blockIdx.x", "flat").replace("    const int2 tile =","    const unsigned flat = Reverse ? gridDim.x - 1 - blockIdx.x : blockIdx.x;\n    const int2 tile =")
text=text[:i]+part+text[j:]
text=text.replace('                fmha_bwd_mma_dq_zero_kernel<DQK, BM6, (kCfg == 9)><<<dim3(static_cast<unsigned>(n_ut) * num_heads, 1, 1), dim3(256)', '''                auto z = (trial & 8) ? fmha_bwd_mma_dq_zero_kernel<DQK,BM6,(kCfg==9),true> : fmha_bwd_mma_dq_zero_kernel<DQK,BM6,(kCfg==9),false>;
                z<<<dim3(static_cast<unsigned>(n_ut) * num_heads, 1, 1), dim3((trial & 16)?128:256)''')
assert 'auto z = (trial & 8)' in text
