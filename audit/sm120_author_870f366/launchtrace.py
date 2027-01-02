"""Inspect the actual default launches. No kernel tuning variables are needed."""
import json,os,tempfile,sys
import torch
import flash_mla.cuda_sm120 as ext
from flash_mla import flash_attn_varlen_func as flash
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('EXT',ext.__file__,torch.cuda.get_device_properties(0))
if "--control" not in sys.argv: assert all(key not in os.environ for key in
    ('FLASH_MLA_SM120_FWD_MMA_CFG','FLASH_MLA_SM120_BWD_MMA_CFG','FLASH_MLA_SM120_VARLEN_GRID'))
torch.manual_seed(91)
b,s,h=4,4096,8
q,k,v,dy=[torch.randn(b*s,h,d,device="cuda",dtype=torch.bfloat16).requires_grad_(i!=3) for i,d in enumerate([192,192,128,128])]
uniform=torch.arange(b+1,device='cuda',dtype=torch.int32)*s
mixed=torch.tensor([0]+[700,500,400,300,196,1000,600,300,100]*b+[0]*(87*b),device='cuda',dtype=torch.int32).cumsum(0,dtype=torch.int32)
def run(cu):
    y,l=flash(q,k,v,cu,cu,s,s,causal=True)
    return torch.autograd.grad(y,(q,k,v),dy)
for _ in range(3): run(mixed); run(uniform)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
    run(uniform)
    run(mixed)
    torch.cuda.synchronize()
with tempfile.TemporaryDirectory() as tmp:
    p=os.path.join(tmp,'flash.json')
    prof.export_chrome_trace(p)
    entries=json.load(open(p))['traceEvents']
names=[]
for event in entries:
    if event.get('cat')!='kernel' or 'fmha' not in event['name']: continue
    n=event['name'].split('(')[0]
    a=event.get('args',{})
    print(n,{k:v for k,v in a.items() if k in ('grid','block','registers per thread','shared memory','warps per SM','blocks per SM','est. achieved occupancy %')})
    names.append(n)
assert sum('fmha_varlen_tile_map_kernel' in n for n in names)==3
assert sum('fwd_mma_tma_kernel' in n for n in names)==2
assert sum('dkdv_tma_kernel' in n for n in names)==2
print('DONE')
