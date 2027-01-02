"""Dense SM120 training regressions. Run with the FlashMLA build to check on PYTHONPATH."""
import itertools
import math
import sys

import torch
import flash_mla.flash_mla_interface as fi


def boundaries(lengths):
    return torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="cuda")


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).mul_(0.5)


def attention_reference(q, k, v, causal):
    """One document. The public causal convention aligns the last query and key."""
    m, n = len(q), len(k)
    h, d = q.shape[1:]
    if n == 0:
        return q[..., :v.size(-1)] * 0, q.new_full((m, h), -math.inf, dtype=torch.float32)
    groups = h // k.size(1)
    keys = k.float().repeat_interleave(groups, dim=1)
    vals = v.float().repeat_interleave(groups, dim=1)
    scores = q.float().transpose(0, 1) @ keys.permute(1, 2, 0) / math.sqrt(d)
    if causal:
        scores.masked_fill_(torch.ones(m, n, device=q.device, dtype=torch.bool).triu(1+n-m), -math.inf)
    lse = scores.logsumexp(-1)
    valid = lse.isfinite().unsqueeze(-1)
    weights = scores.masked_fill(~valid, 0).softmax(-1).masked_fill(~valid, 0)
    return (weights @ vals.transpose(0, 1)).transpose(0, 1), lse.T


def check_close(a, b):
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.e-6)
    assert rel < 0.012, float(rel)


def numerical(d, h, hk, qlens, klens, causal, fixed=False, share=False):
    cq = boundaries(qlens)
    ck = cq if share else boundaries(klens)
    assert not share or qlens == klens
    q, k, v = rand(sum(qlens), h, d), rand(sum(klens), hk, d), rand(sum(klens), hk, 128)
    dy = rand(len(q), h, 128)
    sq, sk = max(qlens), max(klens)
    kw = dict(causal=causal, is_varlen=not fixed, softmax_scale=d ** -0.5)
    y, lse = fi.flash_attn_varlen_func(q, k, v, cq, ck, sq, sk, **kw)
    if h == hk:
        # A partial grid must fail even when the caching allocator contains plausible values.
        buffers = [torch.full_like(t, float("nan")) for t in (q, k, v)]
        got = fi._flash_attn_varlen_backward(dy, q, k, v, y, lse, cq, ck, sq, sk, *buffers, **kw)
        assert all(torch.isfinite(x).all() for x in got), "unwritten or nonfinite gradient"
    x, z, u = [t.detach().float().requires_grad_(True) for t in (q, k, v)]
    refs = [attention_reference(*part, causal) for part in zip(x.split(qlens), z.split(klens), u.split(klens)) if len(part[0])]
    ry, rl = (torch.cat(t) for t in zip(*refs))
    torch.testing.assert_close(lse, rl, atol=3.e-5, rtol=2.e-5)
    check_close(y, ry)
    if h == hk:
        grads = torch.autograd.grad(ry, (x, z, u), dy.float(), allow_unused=True)
        for b, a in zip(grads, got):
            check_close(a, b if b is not None else torch.zeros_like(a))


def isolated(d, h, hk, causal, length):
    cu = boundaries([length, 0, 128])
    m = max(length, 128)
    q = rand(length + 128, h, d)
    k = rand(length + 128, hk, d)
    v = rand(length + 128, hk, 128)
    dy = rand(length + 128, h, 128)

    def run():
        args = [x.detach().requires_grad_(h == hk) for x in (q, k, v)]
        y, l = fi.flash_attn_varlen_func(*args, cu, cu, m, m, causal=causal)
        grads = torch.autograd.grad(y, args, dy) if h == hk else ()
        return [a[:length].detach() for a in (y, l, *grads)]

    ref = run()
    v[length:].fill_(math.inf if length == 65 else math.nan)
    k[length:].fill_(math.nan)
    q[length:].fill_(math.nan)
    dy[length:].fill_(math.nan)
    for i, (a, b) in enumerate(zip(ref, run())):
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"cross-document contamination in tensor {i}"
        if i == 2:
            torch.testing.assert_close(a, b, atol=6.e-5, rtol=0.01)
        else:
            assert torch.equal(a, b), i


def views(d, variant):
    cu = boundaries([33, 0, 96])
    packed = rand(129, 4, 2*d+128).requires_grad_()
    q, k, v = packed.split((d, d, 128), dim=-1)
    a = fi.flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(), cu, cu, 96, 96, causal=True)
    if variant == "qkv":
        b = fi.flash_attn_varlen_qkvpacked_func(packed, cu, 96, d, causal=True)
    elif variant == "kv":
        b = fi.flash_attn_varlen_kvpacked_func(q.contiguous(), packed[:, :, d:].contiguous(), cu, cu, 96, 96, d, causal=True)
    else:
        b = fi.flash_attn_varlen_func(q, k, v, cu, cu, 96, 96, causal=True)
    for x, y in zip(a, b):
        assert torch.equal(x, y), "packed inputs differ from the same contiguous tensors"
    dy = rand(129, 4, 128)
    da = torch.autograd.grad(a[0], packed, dy)[0]
    db = torch.autograd.grad(b[0], packed, dy)[0]
    check_close(da, db)


def strides(d, kind):
    cu = boundaries([0, 65, 132, 0])

    def sample(w):
        if kind == "misaligned":
            return rand(197 * 8 * w + 1)[1:].view(197, 8, w)
        if kind == "transposed":
            return rand(8, 197, w).transpose(0, 1)
        if kind == "step":
            return rand(197, 8, 2*w)[..., ::2]
        if kind == "expanded":
            return rand(197, 1, w).expand(-1, 8, -1)
        return rand(197, 8, w + 1)[..., :w]

    def run(inputs):
        q, k, v, dy = inputs
        y, lse = fi.flash_attn_varlen_func(q, k, v, cu, cu, 132, 132, causal=True)
        return y, lse, *fi._flash_attn_varlen_backward(dy, q, k, v, y, lse, cu, cu, 132, 132, causal=True)

    inputs = [sample(w) for w in (d, d, 128, 128)]
    baseline = run([x.clone(memory_format=torch.contiguous_format) for x in inputs])
    for i, (a, b) in enumerate(zip(baseline, run(inputs))):
        if i == 2:
            check_close(a, b)
        else:
            assert torch.equal(a, b), i


def boundary_views(d, same):
    # Logical boundaries differ from the first three contiguous storage entries.
    # Both interpretations are in bounds, so a layout bug is a numerical failure.
    cq = torch.tensor([0, 64, 65, 96, 129], device="cuda", dtype=torch.int32)[::2]
    ck = cq if same else torch.tensor([0, 60, 63, 97, 129], device="cuda", dtype=torch.int32)[::2]
    q, k, v, dy = [rand(129, 8, w) for w in (d, d, 128, 128)]

    def run(a, b):
        args = [t.detach().requires_grad_() for t in (q, k, v)]
        y, lse = fi.flash_attn_varlen_func(*args, a, b, 66, 66, causal=True)
        return y, lse, *torch.autograd.grad(y, args, dy)

    ref = cq.contiguous()
    for i, (expected, actual) in enumerate(zip(run(ref, ref if same else ck.contiguous()), run(cq, ck))):
        if i == 2:
            check_close(actual, expected)
        else:
            assert torch.equal(actual, expected), i


def cases():
    # Reuse single-buffered dO before a noncausal partial tail, as in sanitize.py.
    yield "reuse", numerical, (128, 2, 2, [259, 0, 129], [385, 0, 143], False)
    # Verify grouped CTA indexing, an incomplete group and distinct query/KV heads.
    for h, hk in ((64, 64), (65, 65), (128, 128), (128, 8)):
        yield "wide", numerical, (192, h, hk, [257, 0, 35], [311, 0, 73], True)
    yield "wide", numerical, (128, 64, 64, [129, 129], [259, 9], False)
    yield "wide", numerical, (192, 64, 64, [257, 31], [193, 193], True)
    lens = [257, 0, 35]
    yield "wide", numerical, (192, 128, 128, lens, lens, True, False, True)
    for d, same in itertools.product((128, 192), (False, True)):
        yield "boundaries", boundary_views, (d, same)
    for d, kind in itertools.product((128, 192), ("misaligned", "transposed", "step", "expanded", "odd")):
        yield "strides", strides, (d, kind)
    for h in (8, 11, 16, 22, 32, 33):
        yield "order", numerical, (192, h, h, [128]*3, [95, 0, 144], True)
        yield "order", numerical, (192, h, h, [256]*2, [256]*2, True, False, True)
    for d, variant in itertools.product((128, 192), ("qkv", "kv", "views")):
        yield "views", views, (d, variant)
    for d, c in itertools.product((128, 192), (False, True)):
        yield "fixed", numerical, (d, 4, 4, [129]*4, [129]*4, c, True)
        yield "fixed", numerical, (d, 3, 3, [48]*3, [193]*3, c, True)
        yield "grouped", numerical, (d, 6, 2, [23, 0, 129, 17], [3, 0, 139, 0], c)
        yield "cross", numerical, (d, 4, 4, [69, 0, 1, 129, 0], [35, 31, 17, 137, 0], c)
        for h, hk in ((8, 8), (6, 2)):
            for length in (15, 64, 65, 127, 128, 193):
                yield "isolate", isolated, (d, h, hk, c, length)
    for h in (1, 8, 22):
        for n in (31, 32, 63, 64, 65, 127, 128, 129):
            lens = [0, n, 5, 0, 129, n, 257, 0, 32, 193] + [0]*23
            yield "packed", numerical, (192, h, h, lens, lens, True, False, True)
    for count in (1023, 1024, 1025, 1536, 2049):
        lens = [0]*count
        lens[0], lens[1], lens[1022], lens[-1] = 1, 63, 129, 169
        yield "packed", numerical, (192, 3, 3, lens, lens, True, False, True)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (12, 0)
    print(torch.cuda.get_device_properties(0), fi.flash_mla_cuda.__file__, flush=True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(919)
    ok = failed = 0
    for label, func, args in cases():
        if len(sys.argv) > 1 and label not in sys.argv[1:]:
            continue
        try:
            func(*args)
        except AssertionError as exc:
            print("FAIL", label, str(args)[:88], str(exc)[:166], flush=True)
            failed += 1
        else:
            ok += 1
    print("RESULT", ok, "passed", failed, "failed")
    sys.exit(1 if failed or not ok else 0)
