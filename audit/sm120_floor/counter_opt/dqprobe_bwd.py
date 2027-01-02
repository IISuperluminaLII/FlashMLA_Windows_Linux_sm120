# Private compact dQ scheduling control, only for shared-cu causal 192/128, H=8.
inc='sm120/prefill/dense/'
source=base/'counter_opt/s2'/inc
text=(source/'fmha_bwd_mma_sm120.cuh').read_text()
(run/inc/'fmha_fwd_mma_sm120.cuh').write_bytes((source/'fmha_fwd_mma_sm120.cuh').read_bytes())
orig='    if constexpr (HeadFirst) {'
assert text.count(orig)==1
text=text.replace(orig,'''    if constexpr (Direct && FixedBase) {
        if (pitch_tiles > 0) {
            const unsigned idx = (blockIdx.x >> 3) * gridDim.y + blockIdx.y;
            if (idx >= unsigned(pitch_tiles)) return;
            const int2 t = tile_map[idx];
            vc = {t.x,t.y,0,int(blockIdx.x & 7),true};
        } else if (pitch_tiles < 0) {
            const int span = -pitch_tiles;
            const int2 t = tile_map[int(blockIdx.x)/span];
            vc = {t.x,t.y,0,int(blockIdx.y)*span + int(blockIdx.x)%span,true};
        } else vc = mma_fwd::varlen_cta(tile_map, num_heads);
    } else if constexpr (HeadFirst) {''')
orig='        if (n_ct > 0) grid = mma_fwd::compact_attention_grid(n_ct, num_heads);'
assert text.count(orig)==1
text=text.replace(orig,orig+'''
        int probe_pitch = pitch_tiles;
        if constexpr (kCfg == 9 && kCausal && DQK == 192) {
            if (direct && num_heads == 8 && n_ct > 0) {
                const char *s = std::getenv("DQ_TRIAL");
                int trial = s ? std::atoi(s) : 0;
                if (trial >= 1 && trial <= 128) {
                    probe_pitch = n_ct;
                    grid = dim3(8*((n_ct+trial-1)/trial),trial,1);
                } else if (trial == -1 || trial == -2 || trial == -4) {
                    probe_pitch = trial;
                    grid = dim3(-trial*n_ct,8/-trial,1);
                }
            }
        }''')
orig='int(v.stride(1))), pitch_tiles);'
assert text.count(orig)==1
text=text.replace(orig,'int(v.stride(1))), probe_pitch);')
