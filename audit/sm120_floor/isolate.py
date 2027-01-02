"""Check document isolation in both directions, including K/V tails and fully masked rows."""
import torch
import math,sys,itertools
from flash_mla import flash_attn_varlen_func
import flash_mla.cuda_sm120 as ext
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('HW',torch.cuda.get_device_properties(0),ext.__file__)
torch.manual_seed(158)
def run(d,h,hk,causal,n,poison):
    cu=torch.tensor([0,n,n,n+128],device='cuda',dtype=torch.int32)
    def t(h,w):return torch.randn(n+128,h,w,device='cuda',dtype=torch.bfloat16)*.5
    q,k,v,dy=t(h,d),t(hk,d),t(hk,128),t(h,128)
    def call():
        x,y,z=[a.detach().requires_grad_(h==hk) for a in (q,k,v)]
        out,lse=flash_attn_varlen_func(x,y,z,cu,cu,max(n,128),max(n,128),causal=causal)
        g=torch.autograd.grad(out,(x,y,z),dy) if h==hk else ()
        return [a[:n].detach() for a in (out,lse,*g)]
    a=call()
    assert all(torch.isfinite(x).all() for x in a)
    v[n:].fill_(poison)
    k[n:].fill_(poison)
    b=call()
    for i,(x,y) in enumerate(zip(a,b)):
        if not torch.isfinite(y).all():return 'nonfinite tensor '+str(i)
        if i==2:
            if float((x.float()-y.float()).norm()/x.float().norm().clamp_min(1e-9))>.0001:return 'dq mismatch'
        elif not torch.equal(x,y):return 'mismatch tensor '+str(i)
    return 'ok'
passed=failed=0
for d,(h,hk),c,n in itertools.product((128,192),((8,8),(6,2)),(True,False),(15,64,65,127,128,193)):
    r=run(d,h,hk,c,n,float('inf') if n==65 else float('nan'))
    print(d,h,hk,c,n,r)
    if r=='ok':passed+=1
    else:failed+=1
print('RESULT',passed,failed)
sys.exit(failed!=0)
