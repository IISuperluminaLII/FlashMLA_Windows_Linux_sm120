"""Per-launch wall split of the CFG=9 backward (memset / delta / main via the kernel's own timing diag, env
FLASH_MLA_SM120_BWD_MMA_DIAG_TIMING=1 -> "[BWD-WALL kcfg=93 ...") and of the whole call, for the uniform row and the
packed layout (compact and K-padded boundary tensors). Numbat MLA shape H=8 192/128, B*T = 16384."""
import itertools
import os
import random
import sys
import time

import torch

from flash_mla.flash_mla_interface import flash_attn_varlen_func, _flash_attn_varlen_backward

H, DQK, DVO = 8, 192, 128
B, T = int(os.environ.get("DIAG_B", "4")), int(os.environ.get("DIAG_T", "4096"))
DOCS = [int(x) for x in os.environ.get("DIAG_DOCS", "700,500,400,300,196,1000,600,300,100").split(",")]


def main():
    dev = torch.device("cuda")
    total = B * T
    g = torch.Generator(device="cpu").manual_seed(5)
    q = (torch.randn(total, H, DQK, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    k = (torch.randn(total, H, DQK, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    v = (torch.randn(total, H, DVO, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    do = (torch.randn(total, H, DVO, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    row = [d * T // 4096 for d in DOCS]
    row[-1] += T - sum(row)
    packed = row * B
    for name, seg in (("uniform", [T] * B), ("compact", packed), ("K=256", packed + [0] * (256 - len(packed))),
                      ("K=1024", packed + [0] * (1024 - len(packed)))):
        cu = torch.tensor([0] + list(itertools.accumulate(seg)), dtype=torch.int32, device=dev)
        o, lse = flash_attn_varlen_func(q, k, v, cu, cu, T, T, softmax_scale=DQK ** -0.5, causal=True)
        o, lse = o.contiguous(), lse.contiguous()
        for _ in range(3):
            _flash_attn_varlen_backward(do, q, k, v, o, lse, cu, cu, T, T, causal=True, softmax_scale=DQK ** -0.5)
        torch.cuda.synchronize()
        sys.stderr.flush()
        print("=== %s (%d sequences)" % (name, len(seg))); sys.stdout.flush()
        t0 = time.perf_counter()
        _flash_attn_varlen_backward(do, q, k, v, o, lse, cu, cu, T, T, causal=True, softmax_scale=DQK ** -0.5)
        torch.cuda.synchronize()
        sys.stderr.flush()
        print("    whole call (diag-perturbed) %.3f ms" % ((time.perf_counter() - t0) * 1e3)); sys.stdout.flush()


if __name__ == "__main__":
    main()
