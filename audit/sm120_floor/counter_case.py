"""Profile one warmed SM120 dense step. Only the selected GPU is visible."""
import hashlib
import itertools
import os
from pathlib import Path
import sys

import torch
import flash_mla.flash_mla_interface as fi

props = torch.cuda.get_device_properties(0)
assert torch.cuda.device_count() == 1 and str(props.uuid) == "8458a740-0aea-740f-c13c-18b24003ad3b"
so = Path(fi.flash_mla_cuda.__file__)
print(props, so, hashlib.sha256(so.read_bytes()).hexdigest())
print("settings", {k:v for k,v in os.environ.items() if k.startswith(("FLASH_MLA_SM120_", "PROBE_"))})
shape = sys.argv[1]
if shape in ("mixed","pad","scattered"):
    h = 8
    ql = kl = [700,500,400,300,196,1000,600,300,100]*4 + [0]*(348 if shape=="mixed" else 1500)
    if shape=="pad":
        kl=ql.copy()
    if shape=="scattered":
        ql=(ql[:9]+[0]*375)*4
        kl=ql.copy()
elif shape == "uniform":
    h = 128
    ql = kl = [4096, 4096]
elif shape == "short":
    h = 8
    ql = kl = [64] * 512 + [0] * 256
elif shape == "unequal":
    h = 128
    ql, kl = [3719,4162], [5527,4162]
else:
    raise ValueError(shape)


def cu(lens):
    return torch.tensor([0, *itertools.accumulate(lens)], device="cuda", dtype=torch.int32)


torch.manual_seed(27)
cq, ck = cu(ql), cu(kl)
if ql is kl:
    ck = cq
sq = 4096 if shape in ("mixed","pad","scattered","short") else max(ql)
sk = 4096 if shape in ("mixed","pad","scattered","short") else max(kl)
q,k,v,dy = [torch.empty(n,h,w,dtype=torch.bfloat16,device="cuda").normal_(std=.5).requires_grad_(i<3)
            for i,(n,w) in enumerate([(sum(ql),192),(sum(kl),192),(sum(kl),128),(sum(ql),128)])]
print("PROFILE",shape,"max",sq,sk,"tokens",len(q),len(k),"heads",h)


def step():
    y, _ = fi.flash_attn_varlen_func(q,k,v,cq,ck,sq,sk,causal=True,
                                    softmax_scale=(292 if shape=="unequal" else 192)**-.5)
    return torch.autograd.grad(y,(q,k,v),dy)


for _ in range(5):
    step()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
result = step()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
assert all(torch.isfinite(t).all() for t in result)
print("DONE")
