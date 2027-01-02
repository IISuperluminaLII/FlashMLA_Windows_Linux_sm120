"""Small cases for Compute Sanitizer, including direct-write boundaries and odd packed tails."""
import sys
import torch
import flash_mla.cuda_sm120 as ext
from flash_mla import flash_attn_varlen_func
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
torch.manual_seed(9021)
print('HW',torch.cuda.get_device_properties(0),ext.__file__)
for lens,h,d in [([0,1,32,63,64,65,0,97,129,33]+[0]*68,2,192),([128]*2,8,192),([192,0,63],2,128)]:
    cu=torch.tensor([0]+lens,device='cuda',dtype=torch.int32).cumsum(0,dtype=torch.int32)
    q,k,v=[torch.randn(sum(lens),h,w,device='cuda',dtype=torch.bfloat16).requires_grad_() for w in (d,d,128)]
    y,l=flash_attn_varlen_func(q,k,v,cu,cu,max(lens),max(lens),causal=True)
    grads=torch.autograd.grad(y,(q,k,v),torch.randn_like(y))
    torch.cuda.synchronize()
    assert all(torch.isfinite(t).all() for t in (y,l,*grads))
    print('PASS',sum(lens),h,d)
if "--extended" in sys.argv:
    for d, h, hk, causal in [(192, 2, 2, True), (128, 2, 2, False), (192, 4, 1, True)]:
        # Reuse the same K/V stage several times before clearing the last partial
        # tile. Independent boundaries also exercise the general dQ reduction.
        qlens = [259, 0, 129]
        klens = [385, 0, 143]
        def prefix(lengths):
            return torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        q, k, v = [torch.randn(rows, heads, width, device="cuda", dtype=torch.bfloat16,
                               requires_grad=h == hk)
                   for rows, heads, width in [(sum(qlens), h, d), (sum(klens), hk, d), (sum(klens), hk, 128)]]
        y, lse = flash_attn_varlen_func(q, k, v, prefix(qlens), prefix(klens), max(qlens), max(klens), causal=causal)
        grads = torch.autograd.grad(y, (q, k, v), torch.randn_like(y)) if h == hk else ()
        assert all(torch.isfinite(t).all() for t in (y, lse, *grads))
        print('PASS reuse', d, h, hk, causal)
print('DONE')
