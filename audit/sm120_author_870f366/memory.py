"""Peak incremental backward allocation for one packed call with each extension."""
import torch
import flash_mla.flash_mla_interface as fi
from duo import settings
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
torch.manual_seed(57)
def run(b):
    h,s=8,4096
    n=b*s
    q,k,v,do=[torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16).mul_(.5) for d in (192,192,128,128)]
    cu=torch.tensor([0]+[700,500,400,300,196,1000,600,300,100]*b+[0]*(87*b),device='cuda',dtype=torch.int32).cumsum(dim=0,dtype=torch.int32)
    def once(name):
        settings(name)
        o,l=fi.flash_attn_varlen_func(q,k,v,cu,cu,s,s,causal=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        grad=fi._flash_attn_varlen_backward(do,q,k,v,o,l,cu,cu,s,s,causal=True)
        torch.cuda.synchronize()
        print('B',b,name,'workspace MiB',fi._bwd_workspace_bytes(n,b*96,s,h,192)/2**20,
              'peak increment MiB',(torch.cuda.max_memory_allocated()-base)/2**20)
        return grad
    a=once('old')
    c=once('auto')
    assert torch.equal(a[1],c[1]) and torch.equal(a[2],c[2])
    r=((a[0].float()-c[0].float()).norm()/a[0].float().norm()).item()
    assert r<0.002
    print('dk,dv equal, dq relative L2',r)
for b in (4,8):run(b)
print('DONE')
