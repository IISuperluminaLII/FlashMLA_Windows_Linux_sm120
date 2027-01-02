"""Check the five input layouts in the user's audit against exact copies and FP64."""
import hashlib
import os
from pathlib import Path
import sys

import torch
import flash_mla.flash_mla_interface as fi

sys.path.insert(0, os.environ["VAP"])
import fmla_bitid as fb

assert torch.cuda.device_count() == 1
prop = torch.cuda.get_device_properties(0)
assert str(prop.uuid) == "8458a740-0aea-740f-c13c-18b24003ad3b"
print(prop, {k:v for k,v in os.environ.items() if k.startswith("FLASH_MLA_SM120_")})
so = Path(fi.flash_mla_cuda.__file__)
print(so, hashlib.sha256(so.read_bytes()).hexdigest())


def unpack(c, seq):
    d = c["dqk"]
    if c["fn"] == "qkvpacked":
        return seq[0].split((d, d, 128), -1)
    if c["fn"] == "kvpacked":
        return (seq[0], *seq[1].split((d, 128), -1))
    return seq


def fp64(c, vals, dy):
    d = c["dqk"]
    scale = torch.tensor(d**-.5, dtype=torch.float32).item()
    q, k, v = [t.detach().double().requires_grad_() for t in vals]
    pos = 0
    outputs, stats = [], []
    for n in c["lens_q"]:
        a, b, w = [t[pos:pos+n].transpose(0,1) for t in (q, k, v)]
        scores = (a @ b.transpose(1, 2)) * scale
        if c["causal"]:
            scores.masked_fill_(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), -torch.inf)
        outputs.append((scores.softmax(-1) @ w).transpose(0, 1))
        stats.append(scores.logsumexp(-1).T)
        pos += n
    y = torch.cat(outputs)
    return (y, torch.cat(stats), *torch.autograd.grad(y, (q,k,v), dy.double()))


@torch.no_grad()
def error(a,b):
    return float((a.double()-b.double()).norm()/b.double().norm().clamp_min(1.e-15))


count = 0
for c in fb.build_cases():
    if c["group"] != "L":
        continue
    x = fb.make_inputs(c,0)
    raw = fb.step(fi,c,x)
    got = (raw["out"], raw["lse"], *unpack(c,[raw["grad"+str(i)] for i in range(len(x["leaves"]))]))
    views = unpack(c,x["leaves"])
    vals = [z.detach().clone(memory_format=torch.contiguous_format).requires_grad_() for z in views]
    q,k,v = vals
    y,lse = fi.flash_attn_varlen_func(q,k,v,x["cu_q"],x["cu_k"],x["msq"],x["msk"],causal=c["causal"])
    contiguous = (y,lse,*torch.autograd.grad(y,vals,x["do"]))
    reference = fp64(c,vals,x["do"])
    errs = []
    for i, (a,b,r) in enumerate(zip(got,contiguous,reference,strict=True)):
        assert torch.isfinite(a).all()
        if i != 2 or os.getenv("FLASH_MLA_SM120_BWD_MMA_CFG") == "0":
            assert torch.equal(a,b), (c["name"],i)
        else:
            assert error(a,b)<.0002
        if i==1:
            torch.testing.assert_close(a.double(),r,atol=3e-5,rtol=2e-5)
        errs.append(error(a,r))
        assert errs[-1]<.012, (c["name"],i,errs)
    count += 1
    print("MATCH", c["name"], "align mod16", [t.data_ptr()%16 for t in views],
          "vs contiguous dQ",error(got[2],contiguous[2]),"vs FP64 O LSE dQ dK dV",errs)
assert count==5
print("PASS layouts",count)
