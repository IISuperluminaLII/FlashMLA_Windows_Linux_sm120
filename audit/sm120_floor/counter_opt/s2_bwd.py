text=(base/'counter_opt/s1/sm120/prefill/dense/fmha_bwd_mma_sm120.cuh').read_text()
(run/'sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').write_text((base/'counter_opt/s1/sm120/prefill/dense/fmha_fwd_mma_sm120.cuh').read_text())
i=text.index('    // Preprocess: delta[token,head]',text.index('void launch_fmha_bwd_mma('))
a=text.index('    auto delta = at::empty(',i)
j=text.index('    tmark(2);',a)
code=text[a:j].replace('    {\n        const int n_th','    auto compute_delta = [&]() {\n        const int n_th').rstrip()[:-1]+'    C10_CUDA_CHECK(cudaGetLastError());\n    };\n\n'
text=text[:i]+'    tmark(1);\n    if constexpr (kCfg != 9) compute_delta();\n'+text[j:]
i=text.index('        if (umap != nullptr) {', text.index('void launch_fmha_bwd_mma('))
text=text[:i]+"""        // Read O while it is still hot and keep the zeroed accumulator
        // resident until dQ reductions. Preserve diagnostic phase ordering.
        if constexpr (kCfg == 9) compute_delta();
"""+text[i:]
i=text.index('    float* dq_acc = nullptr;', text.index('void launch_fmha_bwd_mma('))
text=text[:i]+code+text[i:]
i=text.index('template <int DQK, int BM, bool FixedBase>')
j=text.index('// ---- Launchers',i)
part=text[i:j].replace("blockIdx.x", "flat").replace("    // Only legacy workspaces use the compact map index as the tile address.","""    // The main pass starts at the first document. Clear its tiles last
    // so the initial reductions can hit the recently written cache lines.
    const unsigned flat = FixedBase ? gridDim.x - 1 - blockIdx.x : blockIdx.x;""")
text=text[:i]+part+text[j:]
text=text.replace('    // Stream order: memset -> delta -> dKdV+dQ kernel -> convert.', '    // Both delta and zeroing precede the main kernel on the same stream.')
text=text.replace('        // The workspace holds tile-padded documents. CFG9 computes bases directly. Earlier kernels use a prefix\n        // of ceil(sq/BM)*BM), so the rows really used are sum_b ceil(sq_b/BM)*BM. Two closed-form bounds hold without', '        // CFG9 assigns each document a padded interval. Earlier kernels compute a prefix of the actual\n        // tile counts. Two closed-form bounds cover the padded intervals without')
text=text.replace('        // reading cu_seqlens: (1) batch','        // reading cu_seqlens on the host. (1) batch')
assert 'PROBE' not in text
