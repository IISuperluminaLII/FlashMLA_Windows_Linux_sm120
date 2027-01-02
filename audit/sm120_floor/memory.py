"""Measure incremental backward allocations after forward. Same Q, K, V, dy and cu across builds."""
import torch, os
import flash_mla.flash_mla_interface as fi
from duo import settings
assert torch.cuda.device_count()==1 and "RTX PRO 6000 Blackwell" in torch.cuda.get_device_name()
torch.manual_seed(94)
def sample(b,layout):
    s,h=4096,8
    sizes=[700,500,400,300,196,1000,600,300,100]*b+[0]*(87*b) if layout=="mixed" else [s]*b
    cu=torch.tensor([0]+sizes,device="cuda",dtype=torch.int32).cumsum(0,dtype=torch.int32)
    q,k,v,dy=[torch.randn(b*s,h,d,device="cuda",dtype=torch.bfloat16)*.5 for d in (192,192,128,128)]
    def one(name):
        settings(name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=torch.cuda.memory_allocated()
        o,l=fi.flash_attn_varlen_func(q,k,v,cu,cu,s,s,causal=True)
        torch.cuda.synchronize()
        fwd=(torch.cuda.max_memory_allocated()-start)/2**20
        torch.cuda.reset_peak_memory_stats()
        start=torch.cuda.memory_allocated()
        g=fi._flash_attn_varlen_backward(dy,q,k,v,o,l,cu,cu,s,s,causal=True)
        torch.cuda.synchronize()
        print('MiB',layout,b,name,'fwd',fwd,'bwd',(torch.cuda.max_memory_allocated()-start)/2**20,flush=True)
        return g
    a=one('old')
    z=one('auto')
    assert torch.equal(a[1],z[1]) and torch.equal(a[2],z[2])
    e=((a[0].float()-z[0].float()).norm()/a[0].float().norm()).item()
    assert e < .002
    print('REL',e)
for b in [4,8]:
    for layout in ['mixed','uniform']:sample(b,layout)
print('DONE')
