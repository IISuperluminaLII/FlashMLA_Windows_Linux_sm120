"""Check the user's Vapor fixtures with identical inputs on the selected WSL card."""
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import statistics as st
import sys
import torch
import flash_mla.flash_mla_interface as fi

sys.path.insert(0, os.environ["VAP"])
import fmla_bitid as fb
import fmla_soak as soak

props = torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and str(props.uuid)=="8458a740-0aea-740f-c13c-18b24003ad3b"
print("CARD",props)
assert [os.getenv(f"FLASH_MLA_SM120_{k}_MMA_CFG") for k in ("FWD","BWD")]==["11","9"]
print("TIERS 11 9")
root=Path(os.environ["P"])
paths={"installed":Path(os.environ["ORIGINAL_MLA"]), "branch":Path(os.environ["REF"])}
libs={"branch":fi.flash_mla_cuda}
def choose(label):
    stage,_,value=label.partition(".")
    path,=((paths.get(stage,root/stage))/"flash_mla").glob("cuda_sm120.*so")
    if stage not in libs:
        spec=importlib.util.spec_from_file_location(stage+".cuda_sm120",path)
        lib=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lib)
        libs[stage]=lib
    assert Path(libs[stage].__file__)==path
    fi.flash_mla_cuda=libs[stage]
    os.environ["PROBE_F"]=value or "0"
    os.environ["DQ_TRIAL"]=value or "0"
    print("BUILD", label, hashlib.sha256(path.read_bytes()).hexdigest())

cases={c["name"]:c for c in fb.build_cases()}
for slots in (512,4096,65536):
    tag=f"padded{slots}"
    cases[tag]=dict(cases["v_b2_t16384_docs"], name=tag, K=slots,
                    lens_q=[65,63,128], msq=256, msk=256, alt=None)
def ref64(x,lens):
    scale=float(torch.tensor(192**-.5,dtype=torch.float32))
    chunks=[[] for _ in range(3)]
    pos=0
    for n in lens:
        if not n: continue
        q,k,v=[t[pos:pos+n].detach().transpose(0,1).double().requires_grad_() for t in x["leaves"]]
        s=(q@k.transpose(1,2))*scale
        s=s.masked_fill(torch.ones(n,n,dtype=torch.bool,device="cuda").triu(1),-torch.inf)
        o=s.softmax(-1)@v
        grads=torch.autograd.grad(o,(q,k,v),x["do"][pos:pos+n].transpose(0,1).double())
        for row,t in zip(chunks,grads): row.append(t.transpose(0,1))
        pos+=n
    return tuple(torch.cat(row) for row in chunks)
def rel(a,b):
    return float((a.double()-b.double()).norm()/b.double().norm().clamp_min(1.e-20))
def fixed():
    for name in ["x_fixedlen_b1","x_fixedlen_b2"]:
        c=cases[name]
        x=fb.make_inputs(c,0)
        ref=ref64(x,c['lens_q'])
        q,k,v=x["leaves"]
        for label in sys.argv[2:]:
            choose(label)
            for var in (False,True):
                y,l=fi.flash_attn_varlen_func(q,k,v,x['cu_q'],x['cu_k'],512,512,causal=True,is_varlen=var)
                grad=[torch.full_like(t,torch.nan) for t in (q,k,v)]
                out=fi._flash_attn_varlen_backward(x['do'],q,k,v,y,l,x['cu_q'],x['cu_k'],512,512,*grad,
                                                   causal=True,is_varlen=var)
                missing=[torch.isnan(t).all(dim=(1,2)).view(-1,512).sum(1).tolist() for t in out]
                err=[round(rel(t,r),7) for t,r in zip(out,ref)]
                print("FIXED",name,label,"varlen",var,"untouched rows dQ dK dV",missing,"FP64 relative",err)
                if label=="installed" and not var and name.endswith("b2"):
                    for t in out[1:]:
                        mask=torch.isnan(t).all(dim=(1,2)).reshape(2,512)
                        assert mask[:,256:].all() and not mask[:,:256].any()
                    assert err[0]>.01
                else:
                    assert all(torch.isfinite(t).all() for t in out) and max(err)<.012

def soak_data(i):
    seed=20270102
    gen=torch.Generator(device="cuda").manual_seed(seed*7919+i)
    amp=soak.AMPS[i%len(soak.AMPS)]
    q,k,v,dy=[(torch.randn(32768,8,d,device="cuda",generator=gen,dtype=torch.float32)*(amp if j<2 else 1.)).bfloat16().requires_grad_(j<3)
              for j,d in enumerate((192,192,128,128))]
    bounds=soak.boundaries(i,seed)
    cu=bounds.cuda()
    return dict(cu_q=cu,cu_k=cu,msq=16384,msk=16384,leaves=[q,k,v],do=dy),bounds.diff().tolist()
def run(name,labels,rounds,measure):
    c=cases["v_b2_t16384_full"] if name.startswith("soak") else cases[name]
    if name.startswith("soak"):
        x,lens=soak_data(int(name[4:]))
    else:
        x,lens=fb.make_inputs(c,0),c['lens_q']
    print("CASE",name,"max doc",max(lens),"tokens",sum(lens),"rounds",rounds)
    head_rows=torch.cat([torch.arange(n,dtype=torch.int32) for n in lens if n]).cuda()
    groups=[head_rows<64,(head_rows>=64)&(head_rows<128),head_rows>=128]
    truth=ref64(x,lens)[0] if not measure and max(lens)<=3072 else None
    def launch():
        if measure=="forward":
            return dict(zip(("out","lse"),fi.flash_attn_varlen_func(*x["leaves"],x["cu_q"],x["cu_k"],x["msq"],x["msk"],causal=True)))
        return fb.step(fi,c,x)
    graphs={}
    base=None
    def diffs(a,b):
        n=(a.view(torch.int16)!=b.view(torch.int16)).sum(dim=(1,2))
        return [int(n.sum()),rel(a,b),*[int(n[g].sum()) for g in groups]]
    for label in labels:
        choose(label)
        for _ in range(3): launch()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            data=launch()
        graph.replay()
        assert all(torch.isfinite(z).all() for z in data.values())
        if base is None:
            base={k:v.clone() for k,v in data.items()}
        for k in data:
            if k!='grad0': assert torch.equal(base[k],data[k]),(name,label,k)
        if "grad0" in data:
            dq=data["grad0"]
            cross=diffs(dq,base["grad0"])
            assert cross[1]<.0002
            print("CROSS",name,label,*cross)
            if truth is not None:
                signed=float((dq.double()-truth).mean())
                print("REFERENCE",name,label,"relative",rel(dq,truth),"signed_mean",signed)
            if not measure:
                prev=dq.clone()
                records=[]
                for i in range(rounds):
                    graph.replay()
                    row=diffs(dq,prev)
                    assert row[1]<.0002
                    records.append(row)
                    prev.copy_(dq)
                print("ROWS",name,label,records)
                print("REPEAT",name,label,"median_count",st.median(x[0] for x in records),"median_rel",st.median(x[1] for x in records),
                      "max_rel",max(x[1] for x in records),"max_buckets",*[max(r[j] for r in records) for j in [2,3,4]])
        graphs[label]=(graph,data)
    if measure:
        randomizer=random.Random(41273)
        order=labels.copy()
        timing={k:[] for k in labels}
        reps=2 if max(lens)>8192 else 5
        for i in range(rounds+3):
            randomizer.shuffle(order)
            for k in order:
                g=graphs[k][0]
                g.replay()
                a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(reps): g.replay()
                z.record()
                z.synchronize()
                if i>=3: timing[k].append(a.elapsed_time(z)/reps)
        print("SAMPLES",name,reps,timing)
        old=timing[labels[0]]
        for k,v in timing.items():
            print("TIME",measure,name,k,round(st.median(v),6),"saved",round(100*(1-st.median(v)/st.median(old)),3),"wins",sum(p>q for p,q in zip(old,v)),"/",rounds)

with torch.cuda.stream(torch.cuda.Stream()):
    if sys.argv[1]=="fixed":
        fixed()
    else:
        for name in sys.argv[3].split(","):
            run(name,sys.argv[4:],int(sys.argv[2]),None if sys.argv[1]=="repeat" else sys.argv[1])
    torch.cuda.synchronize()
print("DONE")
