"""Packed tail, threshold and contamination checks for the forward transport trials."""
import hashlib
import importlib.util
import itertools
import math
import os
from pathlib import Path
import sys

import torch
import flash_mla.flash_mla_interface as fi

props=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and str(props.uuid)=="8458a740-0aea-740f-c13c-18b24003ad3b"
print("DEVICE",props)
torch.manual_seed(2138)
torch.set_float32_matmul_precision("highest")
libs={"s2":fi.flash_mla_cuda}
labels=["s2.0",*sys.argv[1:]]
for label in labels:
    stage=label.split('.')[0]
    path,=(Path(os.environ['P'])/stage/"flash_mla").glob("cuda_sm120.*so")
    if stage not in libs:
        spec=importlib.util.spec_from_file_location(stage+".cuda_sm120",path)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        libs[stage]=mod
    assert Path(libs[stage].__file__)==path
    print("BUILD",label,hashlib.sha256(path.read_bytes()).hexdigest())

def select(label):
    stage, mode = label.split(".")
    fi.flash_mla_cuda = libs[stage]
    os.environ["PROBE_F"]=mode

def cu(l):
    return torch.tensor([0,*itertools.accumulate(l),*([sum(l)]*32)],device="cuda",dtype=torch.int32)

def rand(n,w):
    return torch.randn(n,3,w,device="cuda",dtype=torch.bfloat16).mul_(.5).requires_grad_()

def reference(q,k,v,dy,ql,kl,scale):
    x,z,u = [t.detach().double().requires_grad_() for t in (q,k,v)]
    output=[]
    lse=[]
    for a,b,c in zip(x.split(ql),z.split(kl),u.split(kl),strict=True):
        mask=torch.arange(len(b),device="cuda")[None,:] <= torch.arange(len(a),device="cuda")[:,None]+len(b)-len(a)
        s=(a.transpose(0,1) @ b.permute(1,2,0) * scale).masked_fill(~mask,-torch.inf)
        lse.append(s.logsumexp(-1).T)
        p=s.masked_fill(~mask.any(-1)[:,None],0.).softmax(-1).masked_fill(~mask,0.)
        output.append((p@c.transpose(0,1)).transpose(0,1))
    y=torch.cat(output)
    return y,torch.cat(lse),*torch.autograd.grad(y,(x,z,u),dy.double())

def packed(ql,kl,scale,shared):
    q,k,v=rand(sum(ql),192),rand(sum(kl),192),rand(sum(kl),128)
    dy=rand(sum(ql),128).detach()
    a=cu(ql)
    b=a if shared else cu(kl)
    truth=reference(q,k,v,dy,ql,kl,scale)
    for label in labels:
        select(label)
        y,lse=fi.flash_attn_varlen_func(q,k,v,a,b,512,512,causal=True,softmax_scale=scale)
        out=(y,lse,*torch.autograd.grad(y,(q,k,v),dy))
        err=[]
        for i,(t,r) in enumerate(zip(out,truth,strict=True)):
            if i==1:
                torch.testing.assert_close(t.double(),r,atol=3e-5,rtol=2e-5)
                continue
            delta=float((t.double()-r).norm()/r.norm().clamp_min(1e-10))
            assert delta<0.012,(label,i,delta)
            err.append(delta)
        if label=="s2.0":
            base=out
        else:
            for i,(t,r) in enumerate(zip(out,base,strict=True)):
                if i==2:
                    dqrel=float((t.float()-r.float()).norm()/r.float().norm().clamp_min(1e-10))
                    assert dqrel < .0002,(label,dqrel)
                else:
                    assert torch.equal(t,r),(label,i)
            print("MATCH O LSE dK dV",label,"dQ rel",dqrel)
        print("FP64",label,shared,"scale",scale,"rel O dQ dK dV",err)

def poison(n):
    q,k,v=rand(n+128,192),rand(n+128,192),rand(n+128,128)
    a=cu([n,128])
    select("s2.0")
    ref=fi.flash_attn_varlen_func(q,k,v,a,a,512,512,causal=True)
    with torch.no_grad():
        q[n:]=float("nan")
        k[n:]=float("inf")
        v[n:]=float("nan")
    for label in labels:
        select(label)
        out=fi.flash_attn_varlen_func(q,k,v,a,a,512,512,causal=True)
        assert all(torch.equal(u[:n],w[:n]) for u,w in zip(out,ref,strict=True)),(label,n)

def threshold():
    # Two score tiles straddling the existing 8*ln(2) rescale trigger.
    q,k,v=rand(1,192),rand(256,192),rand(256,128)
    a,b=cu([1]),cu([256])
    with torch.no_grad():
        q.zero_()
        q[:,:,0]=1
        k.zero_()
        for score in (5.53125,5.5625):
            k[128:,:,0]=score
            p=torch.softmax(k[:,:,0].double(),dim=0)
            truth=(p[...,None]*v.double()).sum(0)
            for label in labels:
                select(label)
                out=fi.flash_attn_varlen_func(q,k,v,a,b,512,512,causal=True,softmax_scale=1.)
                if label=="s2.0":
                    ref=out
                assert all(torch.equal(u,w) for u,w in zip(out,ref,strict=True)),(label,score)
                err=float((out[0][0].double()-truth).norm()/truth.norm())
                assert err<.012
                print("THRESHOLD",label,score,err)

lens=[15,16,17,31,32,33,63,64,65,127,128,129,191,192,193,255,256,257]
for scale in (192**-.5,292**-.5):
    packed(lens,lens,scale,True)
    packed(lens,lens[1:]+lens[:1],scale,False)
for n in lens:
    poison(n)
print("POISON PASS",len(lens))
threshold()
torch.cuda.synchronize()
print("DONE")
