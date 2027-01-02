"""Measure paired V14 forwards, backwards or training steps on identical CUDA graphs."""
import os, sys, json, importlib.util, random, hashlib, itertools
from pathlib import Path
from statistics import median
import torch
import flash_mla.flash_mla_interface as fi

props=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and str(props.uuid)=="8458a740-0aea-740f-c13c-18b24003ad3b"
assert not any(k.startswith('FLASH_MLA_SM120_') for k in os.environ)
mode=sys.argv[1]
seed,rounds=map(int,sys.argv[2:4])
torch.manual_seed(seed)
rng=random.Random(seed)
candidate=fi.flash_mla_cuda
path=next((Path(os.environ['J'])/"v14/flash_mla").glob("cuda_sm120.*so"))
spec=importlib.util.spec_from_file_location("v14.cuda_sm120",path)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
print(props,mode,seed,rounds)
for lib in [base,candidate]:
    print(lib.__file__,hashlib.sha256(Path(lib.__file__).read_bytes()).hexdigest())
assert base!=candidate
cases=['ref']+sys.argv[4:]
def boundaries(lengths):
    return torch.tensor([0,*itertools.accumulate(lengths)],device='cuda',dtype=torch.int32)
def trial(b,s,h,name,d=192):
    tag=f'{name}-{b}x{s}x{h}-{d}'
    ql=[s]*b
    if name in ['mixed','distinct','noncausal','pad','scattered','interior','late']:
        ql=[700,500,400,300,196,1000,600,300,100]*b
    if name=='scattered':
        ql=(ql[:9]+[0]*375)*b
    if name=='interior':
        ql=(ql[:9]+[0]*87)*b
    if name=='late':
        ql=[0]*(384*b-len(ql))+ql
    if name=='short': ql=[64]*(b*s//64)
    if name=='random':
        gen=random.Random(seed+1)
        ql=[]
        for _ in range(b):
            n=s
            while n:
                length=min(n,gen.randint(16,1148))
                ql.append(length)
                n-=length
    if name!='uniform':
        ql+=[0]*(b*(384 if name=='pad' else 96)-len(ql))
    kl=ql
    sq=sk=s
    if name=='unequal':
        ql,kl=[3719,4162],[5527,4162]
        sq,sk=max(ql),max(kl)
    cq=boundaries(ql)
    ck=cq if ql is kl and name not in ('distinct','pad','scattered','interior','late') else boundaries(kl)
    q,k,v,dy=[torch.randn(n,h,w,device="cuda",dtype=torch.bfloat16).mul_(.5).requires_grad_(i<3)
              for i,(n,w) in enumerate([(sum(ql),d),(sum(kl),d),(sum(kl),128),(sum(ql),128)])]
    def fwd():
        return fi.flash_attn_varlen_func(q,k,v,cq,ck,sq,sk,causal=name!='noncausal')
    def capture(key):
        fi.flash_mla_cuda=base if key in ('ref','ref_repeat') else candidate
        os.environ['PROBE_F']=os.environ['PROBE_B']=key if key.isdigit() else '0'
        if mode=='b':
            y,l=fwd()
            def run():
                return y,l,*torch.autograd.grad(y,(q,k,v),dy,retain_graph=True)
        elif mode=='f':
            run=fwd
        else:
            def run():
                y,l=fwd()
                return y,l,*torch.autograd.grad(y,(q,k,v),dy)
        for _ in range(4): run()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            out=run()
        g.replay()
        return g,out
    order=cases.copy()
    if os.getenv("SHAPES")=="short":
        assert cases==["ref","0","ref_repeat","new_repeat"]
        # Change capture position independently of shuffled measurement order.
        order=["ref","0","new_repeat","ref_repeat"]
        if index>=4:
            order=["ref","ref_repeat","0","new_repeat"]
        j=index%4
        order=order[j:]+order[:j]
        print("CAPTURE",tag,index,*order)
    else:
        rng.shuffle(order)
    graphs={key:capture(key) for key in order}
    with torch.no_grad():
        for key in cases[1:]:
            err=0.
            for i,(a,z) in enumerate(zip(graphs['ref'][1],graphs[key][1],strict=True)):
                assert torch.isfinite(z).all(),(tag,key,i)
                if i!=2:
                    assert torch.equal(a,z),(tag,key,i,(a-z).abs().max().item())
                else:
                    err=float((a.float()-z.float()).norm()/a.float().norm().clamp_min(1e-12))
                    assert err<.0002,(tag,key,i,err)
            print("MATCH",tag,key,err)
    n=2 if h>32 else (10 if name!='uniform' or b*s<20000 else 5)
    def elapsed(key):
        g=graphs[key][0]
        for _ in range(2): g.replay()
        a,e = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):g.replay()
        e.record()
        e.synchronize()
        return a.elapsed_time(e)/n
    vals={key:[] for key in cases}
    for i in range(-3,rounds):
        rng.shuffle(order)
        for key in order:
            t=elapsed(key)
            if i>=0: vals[key].append(t)
    print("DATA",tag,n,json.dumps(vals))
    t0=median(vals["ref"])
    print("SAVED",tag,round(t0,6),' '.join('%s:%+.2f(%d)'%(key,100*(1-median(t)/t0),sum(a>b for a,b in zip(vals['ref'],t))) for key,t in vals.items() if key!='ref'))
suite=[(4,4096,8,'mixed'),(4,4096,8,'short'),(8,4096,8,'mixed'),(4,4096,8,'random'),
       (4,1024,22,'uniform'),(8,4096,8,'uniform'),(2,4096,128,'uniform'),(2,4096,128,'unequal')]
if os.getenv('SHAPES')=='prep':
    suite=[(4,4096,8,'short'),(8,4096,8,'short'),(4,4096,8,'mixed'),(8,4096,8,'mixed'),
           (4,4096,8,'random'),(4,1024,22,'uniform'),(4,4096,8,'noncausal'),(4,4096,8,'mixed',128)]
elif os.getenv('SHAPES')=='gaps':
    suite=[(4,4096,8,l) for l in ['distinct','interior','scattered','late']]+[(4,4096,8,'scattered',128),(8,4096,8,'scattered')]
elif os.getenv('SHAPES')=='prefix':
    suite=[(4,4096,8,l) for l in ['mixed','distinct','pad','noncausal']]+[(4,4096,8,'mixed',128),(8,4096,8,'uniform'),(2,4096,128,'unequal')]
elif os.getenv('SHAPES')=='wide':
    suite=[(b,s,h,'uniform') for b,s,h in [(2,4096,128),(1,8192,128),(4,1024,22),(4,4096,32),(8,4096,8),(4,2048,64),(2,2048,128)]]
elif os.getenv('SHAPES')=='full':
    suite += [(4,4096,8,'uniform'),(8,4096,8,'short'),(16,1024,8,'uniform'),(4,4096,8,'distinct'),
              (4,4096,8,'pad'),(4,4096,8,'noncausal'),(4,4096,8,'mixed',128),(2,2048,32,'uniform')]
with torch.cuda.stream(torch.cuda.Stream()):
    if os.getenv("SHAPES")=="short":
        for index in range(8):
            for b in [4,8]:
                trial(b,4096,8,"short")
    else:
        for args in suite:
            trial(*args)
print("DONE")
