"""One-shot source patch (2026-11-13, packed-row FlashMLA lane): tile-compacted launch grid for varlen calls behind
FLASH_MLA_SM120_VARLEN_GRID=1 (default 0 = legacy grids, tile_map == nullptr, every kernel maps blockIdx as before).
Every replacement must match EXACTLY once; the script refuses a partially patched tree. Run from anywhere:
    python tests/_pfv_patch_varlen_grid.py
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "csrc", "sm120", "prefill", "dense"))
FWD = os.path.join(ROOT, "fmha_fwd_mma_sm120.cuh")
BWD = os.path.join(ROOT, "fmha_bwd_mma_sm120.cuh")

HELPER = r'''
// ---- Varlen TILE-COMPACTED launch grid (FLASH_MLA_SM120_VARLEN_GRID=1, default 0 = legacy) -------------------
// The legacy grid is (ceil(max_seqlen / tile), heads, batch): every sequence gets max_seqlen's tile count and the
// CTAs past its own length exit at once. With a FIXED-SIZE boundary tensor (a torch.compile caller pads cu_seqlens
// with zero-length sequences; batch = K >> documents, max_seqlen = the row length) that is K * ceil(T / tile) * heads
// launches for sum_b ceil(len_b / tile) * heads CTAs of work (measured 2026-11-13, 192/128 H=8 B=4 T=4096, {11, 9}:
// K 64 -> 1024 costs fwd 0.167 -> 0.444 ms, bwd 0.562 -> 1.645 ms of pure empty-CTA turnover).
// Compacted grid: (n_tiles, heads, 1) with n_tiles = floor((total_tokens + batch * (tile - 1)) / tile) >= the exact
// sum (closed form, no host read of cu_seqlens -> CUDA-graph-capture legal), and a device-built map
// tile_map[x] = (sequence b, local tile) filled by fmha_varlen_tile_map_kernel from the cumulative per-sequence tile
// counts (prefix sum of ceil(len / tile)); unused entries stay (-1, -1) and exit. It is used only when it is SMALLER
// than the legacy grid, so a uniform batch (legacy count == the exact sum <= n_tiles) always keeps the legacy grid and
// the legacy block order. `reverse` keeps the causal forward's longest-first order (last tiles launch first).
struct VarlenCta { int b; int x; int gx; bool compact; };
__device__ __forceinline__ VarlenCta varlen_cta(const int2* __restrict__ tile_map) {
    if (tile_map == nullptr)
        return VarlenCta{static_cast<int>(blockIdx.z), static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), false};
    const int2 m = tile_map[blockIdx.x];
    return VarlenCta{m.x, m.y, 0, true};
}

// (a template only so the definition may live in a header included by the forward AND the backward TU)
template <int kTag>
__global__ void fmha_varlen_tile_map_kernel(const int* __restrict__ cu, int batch, int tile,
                                            int2* __restrict__ tile_map, int n_tiles, int reverse) {
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    int prefix = 0, total = 0;
    for (int bb = 0; bb < batch; ++bb) {
        const int len = cu[bb + 1] - cu[bb];
        const int n = len > 0 ? (len + tile - 1) / tile : 0;
        if (bb < b) prefix += n;
        total += n;
    }
    const int len_b = (b < batch) ? (cu[b + 1] - cu[b]) : 0;   // threads past the batch only mark unused entries
    const int n_b = len_b > 0 ? (len_b + tile - 1) / tile : 0;
    for (int t = 0; t < n_b; ++t) {
        const int idx = reverse ? (total - 1 - (prefix + t)) : (prefix + t);
        if (idx >= 0 && idx < n_tiles) tile_map[idx] = make_int2(b, t);
    }
    // entries [total, n_tiles) are unused: marked (-1, -1) here (stride over the launched threads), so no separate
    // memset launch is needed and every entry of the map is written exactly once
    const int nthr = static_cast<int>(gridDim.x * blockDim.x);
    for (int idx = total + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < n_tiles; idx += nthr)
        tile_map[idx] = make_int2(-1, -1);
}

inline bool varlen_grid_enabled() {
    static const bool kOn = []() {
        const char* e = std::getenv("FLASH_MLA_SM120_VARLEN_GRID");
        return e != nullptr && e[0] == '1';
    }();
    return kOn;
}

// Returns the map tensor ([n_tiles, 2] int32, kept alive by the caller until its kernels are enqueued; the stream
// orders any later reuse of the block after them) and sets n_tiles; n_tiles == 0 -> legacy grid (map undefined).
inline at::Tensor make_varlen_tile_map(const c10::cuda::CUDAStream& stream, const at::Tensor& cu, int batch,
                                       int64_t total_tokens, int max_len, int tile, bool reverse, int& n_tiles) {
    n_tiles = 0;
    if (!varlen_grid_enabled() || batch <= 0 || total_tokens <= 0) return at::Tensor();
    const int64_t n_uniform = static_cast<int64_t>(batch) * ((static_cast<int64_t>(max_len) + tile - 1) / tile);
    const int64_t n_total = (total_tokens + static_cast<int64_t>(batch) * (tile - 1)) / tile;
    if (n_total >= n_uniform || n_total <= 0 || n_total > 0x7fffffffLL) return at::Tensor();
    at::Tensor map = at::empty({n_total, 2}, cu.options().dtype(at::kInt));
    const int tpb = 256;
    fmha_varlen_tile_map_kernel<0><<<(batch + tpb - 1) / tpb, tpb, 0, stream.stream()>>>(
        cu.data_ptr<int>(), batch, tile, reinterpret_cast<int2*>(map.data_ptr()), static_cast<int>(n_total),
        reverse ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    n_tiles = static_cast<int>(n_total);
    return map;
}
'''

FWD_EDITS = [
    ("namespace mma_fwd {\n", "namespace mma_fwd {\n" + HELPER),
    ("    const CUtensorMap* __restrict__ tmv) { // rung 10 only (V tensor map); nullptr otherwise\n",
     "    const CUtensorMap* __restrict__ tmv,   // rung 10 only (V tensor map); nullptr otherwise\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"),
    ("    const int b = blockIdx.z, h = blockIdx.y;\n"
     "    // rung-5 reversed q-block order under a causal mask (LPT: the longest CTAs launch first)\n"
     "    const int qb = kCausal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))\n"
     "                           : static_cast<int>(blockIdx.x);\n",
     "    const VarlenCta vc = varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y;\n"
     "    // rung-5 reversed q-block order under a causal mask (LPT: the longest CTAs launch first); the compacted\n"
     "    // grid's map already carries the local tile in that order\n"
     "    const int qb = vc.compact ? vc.x : (kCausal ? (vc.gx - 1 - vc.x) : vc.x);\n"),
    ("    int num_heads, float scale, int max_sq, int max_skv, int lse_head_stride) {\n"
     "    // kRung = the mainloop generation;",
     "    int num_heads, float scale, int max_sq, int max_skv, int lse_head_stride,\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"
     "    // kRung = the mainloop generation;"),
    ("            q, k, v, cu_q, cu_kv, o, lse, num_heads, scale, lse_head_stride, nullptr, nullptr);\n",
     "            q, k, v, cu_q, cu_kv, o, lse, num_heads, scale, lse_head_stride, nullptr, nullptr, tile_map);\n"),
    ("    const int b = blockIdx.z, h = blockIdx.y;\n"
     "    const int qb = (kCfg >= 5 && kCausal) ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x))\n"
     "                                           : static_cast<int>(blockIdx.x);\n",
     "    const VarlenCta vc = varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y;\n"
     "    const int qb = vc.compact ? vc.x : ((kCfg >= 5 && kCausal) ? (vc.gx - 1 - vc.x) : vc.x);\n"),
    ("    int num_heads, float scale, int lse_head_stride) {\n"
     "    static_assert(kCfg == 10 || kCfg == 11",
     "    int num_heads, float scale, int lse_head_stride,\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"
     "    static_assert(kCfg == 10 || kCfg == 11"),
    ("        q, k, v, cu_q, cu_kv, o, lse, num_heads, scale, lse_head_stride, &tmk, &tmv);\n",
     "        q, k, v, cu_q, cu_kv, o, lse, num_heads, scale, lse_head_stride, &tmk, &tmv, tile_map);\n"),
    ("    const int qblocks = (max_sq + kBQ - 1) / kBQ;\n"
     "    dim3 grid(qblocks, num_heads, batch);\n",
     "    const int qblocks = (max_sq + kBQ - 1) / kBQ;\n"
     "    dim3 grid(qblocks, num_heads, batch);\n"
     "    // Varlen tile-compacted grid (env opt-in; see varlen_cta): same block order rule as the kernels' legacy mapping.\n"
     "    constexpr bool kRevOrder = kWs ? kCausal : (kCfg >= 5 && kCausal);\n"
     "    int n_ctiles = 0;\n"
     "    const at::Tensor tile_map_t = make_varlen_tile_map(stream, cu_q, batch, q.size(0), max_sq, kBQ, kRevOrder, n_ctiles);\n"
     "    const int2* tile_map = (n_ctiles > 0) ? reinterpret_cast<const int2*>(tile_map_t.data_ptr()) : nullptr;\n"
     "    if (n_ctiles > 0) grid = dim3(n_ctiles, num_heads, 1);\n"),
    ("            num_heads, scale, static_cast<int>(lse.stride(1)));\n",
     "            num_heads, scale, static_cast<int>(lse.stride(1)), tile_map);\n"),
    ("        num_heads, scale, max_sq, max_skv, lse_head_stride);\n",
     "        num_heads, scale, max_sq, max_skv, lse_head_stride, tile_map);\n"),
]

BWD_EDITS = [
    ("    [[maybe_unused]] const CUtensorMap* __restrict__ tmdo = nullptr) {  // kTma (CFG=9): dO tensor map\n",
     "    [[maybe_unused]] const CUtensorMap* __restrict__ tmdo = nullptr,    // kTma (CFG=9): dO tensor map\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted KV-block grid (nullptr = legacy grid)\n"),
    ("    const int b = blockIdx.z, h = blockIdx.y, nb = blockIdx.x;\n"
     "    [[maybe_unused]] long long tcta0 = 0;\n",
     "    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y, nb = vc.x;\n"
     "    [[maybe_unused]] long long tcta0 = 0;\n"),
    ("    int num_heads, float scale, float* __restrict__ dq_acc) {\n"
     "    static_assert(kCfg == 9 || kCfg == 93",
     "    int num_heads, float scale, float* __restrict__ dq_acc,\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"
     "    static_assert(kCfg == 9 || kCfg == 93"),
    ("        q, k, v, d_o, lse, delta, cu_q, cu_kv, dk, dv, num_heads, scale, dq_acc, &tmq, &tmdo);\n",
     "        q, k, v, d_o, lse, delta, cu_q, cu_kv, dk, dv, num_heads, scale, dq_acc, &tmq, &tmdo, tile_map);\n"),
    ("    int num_heads, float scale, int max_sq, int max_skv,\n"
     "    float* __restrict__ dq_acc) {\n"
     "    if constexpr (kCfg >= 4) {\n",
     "    int num_heads, float scale, int max_sq, int max_skv,\n"
     "    float* __restrict__ dq_acc,\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"
     "    if constexpr (kCfg >= 4) {\n"),
    ("                                                       num_heads, scale, dq_acc);\n"
     "    } else {\n",
     "                                                       num_heads, scale, dq_acc, nullptr, nullptr, tile_map);\n"
     "    } else {\n"),
    ("    const int b = blockIdx.z, h = blockIdx.y, nb = blockIdx.x;\n"
     "    if (h >= num_heads) return;\n",
     "    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y, nb = vc.x;\n"
     "    if (h >= num_heads) return;\n"),
    ("    __nv_bfloat16* __restrict__ dq, int num_heads, float scale, int max_sq, int max_skv) {\n",
     "    __nv_bfloat16* __restrict__ dq, int num_heads, float scale, int max_sq, int max_skv,\n"
     "    const int2* __restrict__ tile_map = nullptr) {   // varlen tile-compacted grid (nullptr = legacy grid)\n"),
    ("    const int b = blockIdx.z, h = blockIdx.y, mb = blockIdx.x;\n"
     "    if (h >= num_heads) return;\n"
     "    const int q0 = cu_q[b], q1 = cu_q[b + 1], kv0 = cu_kv[b], kv1 = cu_kv[b + 1];\n",
     "    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y, mb = vc.x;\n"
     "    if (h >= num_heads) return;\n"
     "    const int q0 = cu_q[b], q1 = cu_q[b + 1], kv0 = cu_kv[b], kv1 = cu_kv[b + 1];\n"),
    ("                                                  const int* __restrict__ cu_q, int num_heads) {\n"
     "    const int b = blockIdx.z, h = blockIdx.y, mb = blockIdx.x;\n",
     "                                                  const int* __restrict__ cu_q, int num_heads,\n"
     "                                                  const int2* __restrict__ tile_map = nullptr) {\n"
     "    const mma_fwd::VarlenCta vc = mma_fwd::varlen_cta(tile_map);\n"
     "    if (vc.b < 0) return;   // unused entry of the tile-compacted grid\n"
     "    const int b = vc.b, h = blockIdx.y, mb = vc.x;\n"),
    ("        const int nblocks = (max_skv + BW_BN - 1) / BW_BN;\n"
     "        dim3 grid(nblocks, num_heads, batch);\n",
     "        const int nblocks = (max_skv + BW_BN - 1) / BW_BN;\n"
     "        dim3 grid(nblocks, num_heads, batch);\n"
     "        // Varlen tile-compacted KV-block grid (env opt-in; mma_fwd::varlen_cta). KV block 0 walks the most queries\n"
     "        // under a causal mask, so the ascending order is already longest-first.\n"
     "        int n_ct = 0;\n"
     "        const at::Tensor tmap_t = mma_fwd::make_varlen_tile_map(stream, cu_kv, batch, k.size(0), max_skv, BW_BN, false, n_ct);\n"
     "        const int2* tmap = (n_ct > 0) ? reinterpret_cast<const int2*>(tmap_t.data_ptr()) : nullptr;\n"
     "        if (n_ct > 0) grid = dim3(n_ct, num_heads, 1);\n"),
    ("reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()), num_heads, scale, dq_acc);\n",
     "reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()), num_heads, scale, dq_acc, tmap);\n"),
    ("reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()), num_heads, scale, max_sq, max_skv, dq_acc);\n",
     "reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()), num_heads, scale, max_sq, max_skv, dq_acc, tmap);\n"),
    ("        const int qtiles = (max_sq + BM6 - 1) / BM6;\n"
     "        dim3 grid(qtiles, num_heads, batch);\n",
     "        const int qtiles = (max_sq + BM6 - 1) / BM6;\n"
     "        dim3 grid(qtiles, num_heads, batch);\n"
     "        int n_ut = 0;\n"
     "        const at::Tensor umap_t = mma_fwd::make_varlen_tile_map(stream, cu_q, batch, total_q, max_sq, BM6, false, n_ut);\n"
     "        const int2* umap = (n_ut > 0) ? reinterpret_cast<const int2*>(umap_t.data_ptr()) : nullptr;\n"
     "        if (n_ut > 0) grid = dim3(n_ut, num_heads, 1);\n"),
    ("            dq_acc, reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()), cq, num_heads);\n",
     "            dq_acc, reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()), cq, num_heads, umap);\n"),
    ("        const int nblocks = (max_sq + BMB - 1) / BMB;\n"
     "        dim3 grid(nblocks, num_heads, batch);\n",
     "        const int nblocks = (max_sq + BMB - 1) / BMB;\n"
     "        dim3 grid(nblocks, num_heads, batch);\n"
     "        int n_qt = 0;\n"
     "        const at::Tensor qmap_t = mma_fwd::make_varlen_tile_map(stream, cu_q, batch, total_q, max_sq, BMB, false, n_qt);\n"
     "        const int2* qmap = (n_qt > 0) ? reinterpret_cast<const int2*>(qmap_t.data_ptr()) : nullptr;\n"
     "        if (n_qt > 0) grid = dim3(n_qt, num_heads, 1);\n"),
    ("            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()), num_heads, scale, max_sq, max_skv);\n",
     "            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()), num_heads, scale, max_sq, max_skv, qmap);\n"),
]


def apply(path, edits, write=True):
    with open(path, "r", encoding="utf-8", newline="") as f:
        src = f.read()
    crlf = "\r\n" in src
    if crlf:
        src = src.replace("\r\n", "\n")
    if "varlen_cta(" in src and path == FWD and "struct VarlenCta" in src:
        print("[WARN] %s already patched; skipping" % os.path.basename(path))
        return True
    if path == BWD and "mma_fwd::varlen_cta(tile_map)" in src:
        print("[WARN] %s already patched; skipping" % os.path.basename(path))
        return True
    for i, (old, new) in enumerate(edits):
        n = src.count(old)
        if n != 1:
            print("[FAILED] %s edit %d: anchor occurs %d times (need 1): %r" % (os.path.basename(path), i, n, old[:90]))
            return False
        src = src.replace(old, new)
    if crlf:
        src = src.replace("\n", "\r\n")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(src)
    print("[OK] %s: %d edits" % (os.path.basename(path), len(edits)))
    return True


if __name__ == "__main__":
    ok = apply(FWD, FWD_EDITS, write=False) and apply(BWD, BWD_EDITS, write=False)   # dry run: all anchors first
    ok = ok and apply(FWD, FWD_EDITS) and apply(BWD, BWD_EDITS)
    print("DONE" if ok else "FAILED")
    sys.exit(0 if ok else 1)
