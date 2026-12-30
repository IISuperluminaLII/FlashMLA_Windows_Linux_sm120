"""
Cost of a FIXED-SIZE boundary tensor on the sm120 dense prefill varlen path (packed-row FlashMLA, 2026-11-13).

Rows: for each (B, T) trainer shape (Numbat MLA: H = 8, 192/128, causal) time forward and backward (ms, warm, synced)
  uniform        B documents of T tokens (the unpacked DD row, the reported-performance reference)
  compact        the packed layout with exactly its documents as boundaries
  K=<n>          the same layout with the boundary tensor padded to n sequences (zero-length tail)
TF uses the benches' convention (fwd 2*H*sum(L^2)*(Dqk+Dvo)*0.5 causal; bwd 2.5x fwd).
Env: FLASH_MLA_SM120_FWD_MMA_CFG / FLASH_MLA_SM120_BWD_MMA_CFG select the rungs (latched once per process).
Layout: BENCH_LAYOUT = "tails" (default; ~5 documents per 4096 tokens with short ones) | "short" (64-token documents)
"""
import itertools
import os
import sys
import time

import torch

from flash_mla.flash_mla_interface import flash_attn_varlen_func, _flash_attn_varlen_backward

H, DQK, DVO = int(os.environ.get("BENCH_H", "8")), 192, 128
SHAPES = [(4, 4096), (8, 2048), (16, 1024)]
KS = [int(x) for x in os.environ.get("BENCH_KS", "32,64,128,256,1024").split(",") if x]
LAYOUT = os.environ.get("BENCH_LAYOUT", "tails")
ITERS = int(os.environ.get("BENCH_ITERS", "30"))


def row_layout(T, rng):
    if LAYOUT == "short":
        return [64] * (T // 64)
    # tails-like: documents shorter than 1024 best-fit packed into the row (lengths drawn log-uniform 16..1023)
    seg, left = [], T
    while left > 0:
        L = int(min(left, max(2, round(2 ** rng.uniform(4, 10)))))
        if left - L < 2:
            L = left
        seg.append(L); left -= L
    return seg


def timeit(fn):
    for _ in range(5):
        fn()
    best = 1e9
    for _ in range(5):                      # min of 5 timed bursts (launch-level effects are ~0.01 ms)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / ITERS * 1e3)
    return best


def main():
    import random
    dev = torch.device("cuda")
    scale = DQK ** -0.5
    print("[INFO] rungs fwd=%s bwd=%s layout=%s H=%d %d/%d" % (os.environ.get("FLASH_MLA_SM120_FWD_MMA_CFG", "0"),
          os.environ.get("FLASH_MLA_SM120_BWD_MMA_CFG", "0"), LAYOUT, H, DQK, DVO))
    for B, T in SHAPES:
        rng = random.Random(1000 + T)
        total = B * T
        g = torch.Generator(device="cpu").manual_seed(T)
        q = (torch.randn(total, H, DQK, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        k = (torch.randn(total, H, DQK, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        v = (torch.randn(total, H, DVO, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        do = (torch.randn(total, H, DVO, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        packed = list(itertools.chain.from_iterable(row_layout(T, rng) for _ in range(B)))
        variants = [("uniform", [T] * B), ("compact(%d docs)" % len(packed), packed)]
        for K in KS:
            if K >= len(packed):
                variants.append(("K=%d" % K, packed + [0] * (K - len(packed))))
        if os.environ.get("BENCH_FOLD", "0") == "1":
            # data.rp_row_plan = packed_fixed: the UNIFORM bucket batch seen as documents of fixed 4096-token rows --
            # the same token stream and boundaries, a K = 384 padded boundary tensor and max_seqlen = 4096
            variants = [("uniform", [T] * B), ("folded K=384 msl=4096", [T] * B + [0] * (384 - B))]
        for name, seg in variants:
            MSL = 4096 if name.startswith("folded") else T
            cu = torch.tensor([0] + list(itertools.accumulate(seg)), dtype=torch.int32, device=dev)
            fl = 2.0 * H * sum(float(L) * L for L in seg) * (DQK + DVO) * 0.5
            o, lse = flash_attn_varlen_func(q, k, v, cu, cu, MSL, MSL, softmax_scale=scale, causal=True)
            o, lse = o.contiguous(), lse.contiguous()
            f_ms = timeit(lambda: flash_attn_varlen_func(q, k, v, cu, cu, MSL, MSL, softmax_scale=scale, causal=True))
            torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
            b_ms = timeit(lambda: _flash_attn_varlen_backward(do, q, k, v, o, lse, cu, cu, MSL, MSL, causal=True,
                                                              softmax_scale=scale))
            peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            print("  B=%2d T=%4d %-18s fwd %7.3f ms %6.1f TF | bwd %7.3f ms %6.1f TF | bwd peak %7.1f MiB | sumL2/T2B %.3f"
                  % (B, T, name, f_ms, fl / f_ms / 1e9, b_ms, 2.5 * fl / b_ms / 1e9, peak,
                     sum(float(L) * L for L in seg) / (float(T) * T * B)))
        sys.stdout.flush()
    print("BENCH_DONE")


if __name__ == "__main__":
    main()
