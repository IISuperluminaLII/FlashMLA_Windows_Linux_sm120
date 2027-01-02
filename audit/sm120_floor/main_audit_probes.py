"""Reproduce the supplied main audit's safe examples on the pinned SM120 WSL build."""
import hashlib
import os
from pathlib import Path
import sys

import torch
import flash_mla.flash_mla_interface as fi

assert torch.cuda.device_count() == 1
props = torch.cuda.get_device_properties(0)
assert str(props.uuid) == "8458a740-0aea-740f-c13c-18b24003ad3b" and (props.major, props.minor) == (12, 0)
so = Path(fi.flash_mla_cuda.__file__)
print(props, so, hashlib.sha256(so.read_bytes()).hexdigest())
print("SETTINGS", {k:v for k,v in os.environ.items() if k.startswith("FLASH_MLA_SM120_")})
torch.manual_seed(42)
bf = dict(device="cuda", dtype=torch.bfloat16)
failures = []


def check(label, condition, *details):
    print("PASS" if condition else "FAIL", label, *details, flush=True)
    if not condition:
        failures.append(label)


def integers(data):
    return torch.tensor(data, device="cuda", dtype=torch.int32)


def dense():
    cu = integers([0, 2])
    packed = torch.zeros(2, 1, 384, **bf)
    packed[0, :, 256:] = 2
    packed[1, :, 256:] = 4
    for label, call in [
        ("packed QKV", lambda: fi.flash_attn_varlen_qkvpacked_func(packed, cu, 2, 128)),
        ("packed KV", lambda: fi.flash_attn_varlen_kvpacked_func(
            packed[:, :, :128], packed[:, :, 128:], cu, cu, 2, 2, 128)),
    ]:
        try:
            y, _ = call()
        except RuntimeError as exc:
            # Installed CFG11 rejects these views on the host, before launching.
            if "needs packed [tokens][heads][dim] k/v" not in str(exc):
                raise
            check(label, False, str(exc))
        else:
            check(label, bool((y == 3).all()), y[:, 0, 0].tolist(), "expected 3,3")
    for d in (128, 192):
        c = integers([0, 128, 256])
        q, k, v, dy = [torch.randn(256, 2, w, **bf) for w in (d, d, 128, 128)]
        y, l = fi.flash_attn_varlen_func(q, k, v, c, c, 128, 128, is_varlen=False)
        buffers = [torch.full_like(x, float("nan")) for x in (q, k, v)]
        grads = fi._flash_attn_varlen_backward(dy, q, k, v, y, l, c, c, 128, 128, *buffers, is_varlen=False)
        missing = [(~g.isfinite().all(dim=(1,2))).sum().item() for g in grads]
        check(f"fixed d={d}", missing == [0, 0, 0], "nonfinite rows dQ/dK/dV", missing)
        for varlen in (True, False):
            q, k, v = [torch.zeros(n, 1, w, requires_grad=True, **bf) for n,w in [(1,d),(2,d),(2,128)]]
            y, l = fi.flash_attn_varlen_func(q, k, v, integers([0, 1]), cu, 1, 2, causal=True, is_varlen=varlen)
            dv = torch.autograd.grad(y, (q, k, v), torch.ones_like(y))[2]
            check(f"causal 1:2 d={d} varlen={varlen}", bool((dv==.5).all()), "dV", dv[:,0,0].tolist())
    q = torch.zeros(1,4,192,**bf)
    k = torch.zeros(1,2,192,**bf)
    v = torch.zeros(1,2,128,**bf)
    v[:,1] = 1
    c = integers([0,1])
    y, _ = fi.flash_attn_varlen_func(q,k,v,c,c,1,1,causal=True)
    check("GQA 4:2", y[0,:,0].tolist()==[0,0,1,1], y[0,:,0].tolist())


def unequal():
    for d in (128,192):
        maximum = [0.] * 4
        count = 0
        for n in (31,32,33,63,64,65):
            for a,b in ((n,n+1),(n+1,n)):
                q,k,v = [torch.randn(m,2,w,requires_grad=True,**bf) for m,w in [(a,d),(b,d),(b,128)]]
                y,l = fi.flash_attn_varlen_func(q,k,v,integers([0,a]),integers([0,b]),a,b,causal=True)
                dy = torch.randn_like(y)
                g = torch.autograd.grad(y,(q,k,v),dy)
                x,z,u = [t.detach().double().requires_grad_() for t in (q,k,v)]
                scores = x.transpose(0,1) @ z.permute(1,2,0) / d**0.5
                mask = torch.arange(b, device='cuda')[None,:] <= torch.arange(a,device='cuda')[:,None]+b-a
                scores = scores.masked_fill(~mask, -torch.inf)
                lr = scores.logsumexp(-1).T
                p = scores.masked_fill(~mask.any(-1)[:,None], 0.).softmax(-1).masked_fill(~mask,0.)
                yr = (p @ u.transpose(0,1)).transpose(0,1)
                gr = torch.autograd.grad(yr,(x,z,u),dy.double())
                with torch.no_grad():
                    errs = [float((t.double()-r).norm()/r.norm().clamp_min(1e-10))
                            for t,r in zip((y,*g),(yr,*gr),strict=True)]
                maximum = [max(err, old) for err,old in zip(errs,maximum)]
                ok = all(e < .012 for e in errs) and torch.allclose(l.double(),lr,atol=3e-5,rtol=2e-5)
                if not ok:
                    print("Mismatch", d,a,b,errs)
                count += int(ok)
        check(f"FP64 unequal d={d}",count==12,count,"/12 max rel O,dQ,dK,dV",maximum)


def empty_rows():
    # Both physical pages exist. Invalid sparse entries use only the documented -1 sentinel.
    q = torch.zeros(2,1,128,576,**bf)
    cache = torch.ones(2,64,1,576,**bf)
    lengths = integers([0,64])
    metadata = fi.get_mla_metadata(lengths,128,1,128)
    out,lse = fi.flash_mla_with_kvcache(q,cache,integers([[0],[1]]),lengths,512,*metadata)
    check("dense decode empty output", bool((out[0]==0).all()))
    check("dense decode empty LSE",bool(torch.isposinf(lse[0]).all()),"actual",lse[0].flatten()[0].item())
    ix = torch.full((1,1,128),-1,dtype=torch.int32,device='cuda')
    out,m,lse = fi.flash_mla_sparse_fwd(q[0],cache[0],ix,576**-.5)
    check("sparse all-invalid output",bool((out==0).all()))
    check("sparse all-invalid max",bool(torch.isneginf(m).all()),"actual",m.flatten()[0].item())
    print("sparse all-invalid LSE",lse.flatten()[0].item())


dense()
if "--default" in sys.argv:
    unequal()
if "--sentinels" in sys.argv:
    empty_rows()
torch.cuda.synchronize()
print("FAILED CHECKS", len(failures), failures)
sys.exit(int(bool(failures)))
