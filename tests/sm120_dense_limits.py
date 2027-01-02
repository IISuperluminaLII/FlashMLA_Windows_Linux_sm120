"""SM120 dense launch boundaries and caller-owned forward buffers."""
import os
import sys
import torch
from flash_mla import flash_mla_interface as fi


def many_sequences(width, n):
    # Uniform singleton sequences are the worst case for grid.z. No padding
    # can be removed by the ordinary compact-grid throughput heuristic.
    cu = torch.arange(n + 1, device="cuda", dtype=torch.int32)
    # Signed units keep O*dO and V*dO exactly representable in both reductions.
    q, k, v, do = [torch.empty(n, 1, d, device="cuda", dtype=torch.bfloat16)
                   .bernoulli_().mul_(2).sub_(1).requires_grad_(j < 3)
                   for j, d in enumerate((width, width, 128, 128))]
    out, lse = fi.flash_attn_varlen_func(q, k, v, cu, cu, 1, 1, causal=True)
    torch.cuda.synchronize()
    assert torch.equal(out, v)
    torch.testing.assert_close(lse, (q.float() * k.float()).sum(-1) * width**-.5,
                               atol=3e-5, rtol=2e-5)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
    assert torch.equal(dv, do)
    for t in (dq, dk):
        torch.testing.assert_close(t, torch.zeros_like(t), atol=1e-6, rtol=0)
    print("PASS batch", n, width)


def buffers(width):
    n, h = 137, 4
    cu = torch.tensor([0, 71, n], device="cuda", dtype=torch.int32)
    q, k, v = [torch.randn(n, h, d, device="cuda", dtype=torch.bfloat16)
               for d in (width, width, 128)]
    args = (q, k, v, cu, cu, 71, 71)
    y, l = fi._flash_attn_varlen_forward(*args, causal=True)
    for padded in (False, True):
        backing = torch.full((n, h, 256 if padded else 128), torch.nan,
                             device=q.device, dtype=q.dtype)
        out = backing[..., :128]
        lse = torch.full((n, h), torch.nan, device=q.device, dtype=torch.float32)
        fi._flash_attn_varlen_forward(*args, out=out, lse=lse, causal=True)
        assert torch.equal(l, lse), "wrong values in caller's row-major LSE"
        assert torch.equal(y, out), "wrong values in caller's output view"
        assert torch.isnan(backing[..., 128:]).all()
    print("PASS buffers", width)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (12, 0)
    print(fi.flash_mla_cuda.__file__, {k: v for k, v in os.environ.items() if k.startswith("FLASH_MLA_SM120_")})
    torch.manual_seed(48)
    for width in (128, 192):
        if "batch" in sys.argv or len(sys.argv) == 1:
            for n in (65535, 65536, 65537):
                many_sequences(width, n)
        if "buffers" in sys.argv or len(sys.argv) == 1:
            buffers(width)
