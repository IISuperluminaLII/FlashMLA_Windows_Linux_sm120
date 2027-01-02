"""Handle an empty batch or only queries, with no key/value rows."""
import torch,sys
import flash_mla.cuda_sm120 as ext
from flash_mla import flash_attn_varlen_func
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('HW',torch.cuda.get_device_properties(0),ext.__file__)
for m,n in [(47,0),(0,47),(0,0)]:
    for d in (128,192):
        x,k,v=[torch.randn(i,4,j,device='cuda',dtype=torch.bfloat16).requires_grad_() for i,j in ((m,d),(n,d),(n,128))]
        a,b=[torch.tensor([0,0,l, l],device='cuda',dtype=torch.int32) for l in (m,n)]
        y,lse=flash_attn_varlen_func(x,k,v,a,b,m,n,causal=True)
        assert torch.isneginf(lse).all() and torch.count_nonzero(y)==0
        grads=torch.autograd.grad(y,(x,k,v),torch.ones_like(y))
        assert all(torch.count_nonzero(g)==0 for g in grads)
        print('PASS',m,n,d)
print('DONE')
