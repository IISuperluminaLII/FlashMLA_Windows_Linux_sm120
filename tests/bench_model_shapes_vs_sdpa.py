"""fwd+bwd attention cost at the two training models' REAL shapes (192/128 MLA geometry, bf16, causal):
  7b_lowvram   : micro_batch 4, seq 1024, 22 heads   (src/example_training/train_7b_lowvram.py)
  numbat 2.2b  : micro_batch 8, seq 4096,  8 heads   (src/eval/numbat_eval/recipe.py PROVISIONAL + model mla)
OURS = flash_attn_varlen_func at the env's kernel tiers; SDPA = torch scaled_dot_product_attention (is_causal).
Both timed through autograd (forward + grad wrt q, k, v), min over iterations, CUDA events."""
import os, torch
import torch.nn.functional as F
from flash_mla.flash_mla_interface import flash_attn_varlen_func
DEV = "cuda"
torch.manual_seed(0)


def min_ms(fn, iters=30, warmup=8):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e))
    return best


def run(name, B, S, H, Dqk=192, Dvo=128):
    scale = Dqk ** -0.5
    total = B * S
    cu = torch.arange(0, total + 1, S, device=DEV, dtype=torch.int32)
    q = torch.randn(total, H, Dqk, device=DEV, dtype=torch.bfloat16).mul_(0.5).requires_grad_(True)
    k = torch.randn(total, H, Dqk, device=DEV, dtype=torch.bfloat16).mul_(0.5).requires_grad_(True)
    v = torch.randn(total, H, Dvo, device=DEV, dtype=torch.bfloat16).mul_(0.5).requires_grad_(True)
    g = torch.randn(total, H, Dvo, device=DEV, dtype=torch.bfloat16)
    qs = q.detach().view(B, S, H, Dqk).transpose(1, 2).contiguous().requires_grad_(True)
    ks = k.detach().view(B, S, H, Dqk).transpose(1, 2).contiguous().requires_grad_(True)
    vs = v.detach().view(B, S, H, Dvo).transpose(1, 2).contiguous().requires_grad_(True)
    gs = g.view(B, S, H, Dvo).transpose(1, 2).contiguous()

    def ours():
        out, _ = flash_attn_varlen_func(q, k, v, cu, cu, S, S, softmax_scale=scale, causal=True, is_varlen=True)
        torch.autograd.grad(out, [q, k, v], g)

    def sdpa():
        out = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
        torch.autograd.grad(out, [qs, ks, vs], gs)

    with torch.no_grad():
        o1, _ = flash_attn_varlen_func(q, k, v, cu, cu, S, S, softmax_scale=scale, causal=True, is_varlen=True)
        o2 = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale).transpose(1, 2).reshape(total, H, Dvo)
        cos = F.cosine_similarity(o1.float().flatten(), o2.float().flatten(), dim=0).item()
    a, b = min_ms(ours), min_ms(sdpa)
    # backward ONLY: the graph is built once outside the timed region and retained
    out_f, _ = flash_attn_varlen_func(q, k, v, cu, cu, S, S, softmax_scale=scale, causal=True, is_varlen=True)
    out_s = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
    ab = min_ms(lambda: torch.autograd.grad(out_f, [q, k, v], g, retain_graph=True))
    bb = min_ms(lambda: torch.autograd.grad(out_s, [qs, ks, vs], gs, retain_graph=True))
    print(f"  {name:12s} BWD ONLY: OURS {ab:8.3f} ms | SDPA {bb:8.3f} ms | ours is {bb / ab:5.2f}x   (fwd only: OURS {a - ab:7.3f} ms | SDPA {b - bb:7.3f} ms)")
    print(f"  {name:12s} b={B} S={S} H={H} 192/128: OURS {a:8.3f} ms | SDPA {b:8.3f} ms | ours is {b / a:5.2f}x | out cos {cos:.6f}")


if __name__ == "__main__":
    print(f"[INFO] {torch.cuda.get_device_name(0)} fwd_cfg={os.environ.get('FLASH_MLA_SM120_FWD_MMA_CFG')} bwd_cfg={os.environ.get('FLASH_MLA_SM120_BWD_MMA_CFG')}")
    run("7b_lowvram", 4, 1024, 22)
    run("numbat2.2b", 8, 4096, 8)
    print("MODEL_SHAPES_DONE")
