"""Check the tighter bound only on the SM120 192/128 BF16 training route."""
import os
import torch
import flash_mla.flash_mla_interface as fi
print(torch.cuda.get_device_properties(0),fi.flash_mla_cuda.__file__)
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
assert fi.FLASH_MLA_LOADED_VARIANT=='sm120' and os.environ['FLASH_MLA_SM120_BWD_MMA_CFG']=='9'
torch.manual_seed(57)
original=fi._bwd_workspace_bytes
def tight(n,b,m,h,d):
    assert d==192
    return 4*h*d*min(b*((m+31)//32)*32,((n+b*31)//32)*32)
def run(b):
    h,s=8,4096
    n=b*s
    q,k,v,do=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16).mul_(.5) for d in [192,192,128,128]]
    cu=torch.tensor([0]+[700,500,400,300,196,1000,600,300,100]*b+[0]*(87*b),device='cuda',dtype=torch.int32).cumsum(dim=0,dtype=torch.int32)
    o,l=fi.flash_attn_varlen_func(q,k,v,cu,cu,s,s,causal=True)
    def once(fn):
        fi._bwd_workspace_bytes=fn
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        grad=fi._flash_attn_varlen_backward(do,q,k,v,o,l,cu,cu,s,s,causal=True)
        torch.cuda.synchronize()
        print('B',b,fn.__name__,'scratch MiB',fn(n,b*96,s,h,192)/2**20,'incremental peak MiB',(torch.cuda.max_memory_allocated()-base)/2**20)
        return grad
    a=once(original)
    c=once(tight)
    assert torch.equal(a[1],c[1]) and torch.equal(a[2],c[2])
    r=((a[0].float()-c[0].float()).norm()/a[0].float().norm()).item()
    assert r<0.002
    print('dk,dv equal, dq relative L2',r)
for b in [4,8]: run(b)
print('DONE')
