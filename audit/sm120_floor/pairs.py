"""Time alternating graph replays of identical tensors, with a correctness gate before each run."""
import os, sys, importlib.util, json, random, statistics as st, itertools
from pathlib import Path
import torch
import flash_mla.flash_mla_interface as fi

props=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in props.name and (props.major,props.minor)==(12,0)
seed=int(os.getenv('SEED','1234'))
rounds=int(os.getenv('ROUNDS','15'))
torch.manual_seed(seed)
rng=random.Random(seed)
mode=sys.argv[1]
ext=fi.flash_mla_cuda
ref_path=Path(sys.argv[2])/'flash_mla'
spec=importlib.util.spec_from_file_location("ref.cuda_sm120",str(next(ref_path.glob('cuda_sm120.*so'))))
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
print('HW',props,torch.__version__,torch.version.cuda)
print('MODE',mode,seed,rounds,'BASE',base.__file__,'CANDIDATE',ext.__file__,flush=True)
def capture(b,s,h,layout):
    size=b*s
    lens=[s]*b
    if layout=='mixed':lens=[700,500,400,300,196,1000,600,300,100]*b
    if layout=='short':lens=[64]*(size//64)
    if layout=='random':
        lens=[]
        for _ in range(b):
            n=s
            while n:
                j=min(n,rng.randint(25,832))
                lens.append(j)
                n-=j
    if layout!='uniform':lens+=[0]*(96*b-len(lens))
    assert sum(lens)==size
    cu=torch.tensor([0]+list(itertools.accumulate(lens)),device='cuda',dtype=torch.int32)
    q,k,v,do=[torch.randn(size,h,d,device='cuda',dtype=torch.bfloat16).mul_(0.5).requires_grad_(i<3) for i,d in enumerate([192,192,128,128])]
    if mode=='views':
        q,k,v=torch.cat([q,k,v],dim=2).detach().requires_grad_().split([192,192,128],dim=2)
        print('STRIDES',q.stride(),k.stride(),v.stride())
    shape=f'{b}x{s}x{h}_{layout}'
    def run():
        y,l=fi.flash_attn_varlen_func(q,k,v,cu,cu,s,s,causal=True)
        return y,l,*torch.autograd.grad(y,(q,k,v),do)
    cases={'base':{},'new':{}}
    if mode=='store':
        cases['reverse']=dict(DQ=1)
        if layout=='uniform':
            cases.update(linear=dict(DQ=2),backwards=dict(DQ=3),diagonal=dict(DIAG=1))
    if mode=='v1':
        cases.update(direct=dict(DIRECT=1),delta=dict(DELTA=1),both=dict(DIRECT=1,DELTA=1))
        if layout=='uniform':
            for group in [1,4,8,16,s//64]:
                cases[f'g{group}']=dict(GROUP=group,DELTA=1)
    if mode=='v2':
        cases.update({k:{k:1} for k in ('STATS','FAST','PRE','STORES')})
    if mode=='v3' or mode=='discovery':
        cases.update({k:{k:1} for k in (('SWAP','LOCAL') if layout=='uniform' else ('SPLIT','TRIM'))})
        if layout!='uniform':cases.update(both=dict(SPLIT=1,TRIM=1))
    if mode=='width' and layout=='uniform':
        for width in dict.fromkeys([4,8,16,32,h]):
            if width<=h:
                cases[f'w{width}']=dict(WIDTH=width)
    graphs={}
    for name,flags in cases.items():
        for key in list(os.environ):
            if key.startswith('TRY_'):del os.environ[key]
        for k1,v1 in flags.items(): os.environ['TRY_'+k1]=str(v1)
        fi.flash_mla_cuda=base if name=='base' else ext
        for _ in range(4):run()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):res=run()
        g.replay()
        graphs[name]=g,res
    for name in list(cases)[1:]:
        rel=[]
        for j,(a,c) in enumerate(zip(graphs['base'][1],graphs[name][1])):
            assert torch.isfinite(c).all() and torch.isfinite(a).all()
            if j!=2 and mode!='accuracy': assert torch.equal(c,a),(shape,name,j,(a-c).abs().max().item())
            r=((a.float()-c.float()).norm()/a.float().norm().clamp_min(1.e-12)).item()
            assert r < .002,(shape,name,j,r)
            rel.append(r)
        print('CHECK',shape,name,rel)
    reps=max(2,min(16,250000//(size*h))) if layout=='uniform' else 10
    if mode=='final':reps=5 if layout=='uniform' and size*h>180000 else 12
    def event(key):
        graph=graphs[key][0]
        graph.replay()
        graph.replay()
        a,c=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):graph.replay()
        c.record()
        c.synchronize()
        return a.elapsed_time(c)/reps
    order=list(cases)
    data={k:[] for k in order}
    for rnd in range(rounds+3):
        rng.shuffle(order)
        for key in order:
            ms=event(key)
            if rnd>=3:data[key].append(ms)
    print('DATA',shape,json.dumps(data),flush=True)
    ctrl=st.median(data['base'])
    print('MEDIAN',shape,'ms',round(ctrl,5),{k:(round(st.median(d),5),round(100*(1-st.median(d)/ctrl),2),sum(x>y for x,y in zip(data['base'],d))) for k,d in data.items() if k!='base'},flush=True)

suite=[(4,4096,8,'short'),(4,4096,8,'mixed'),(8,4096,8,'mixed'),(8,4096,8,'uniform'),(4,4096,8,'uniform'),(4,1024,22,'uniform'),(16,1024,8,'uniform')]
if mode=='final':suite.extend([(8,4096,8,'short'),(4,4096,8,'random'),(2,2048,16,'uniform'),(2,4096,128,'uniform')])
if mode=='discovery':
    suite=[(2,1024,8,'uniform'),(4,1024,16,'uniform'),(2,1024,22,'uniform'),(1,4096,8,'uniform'),(2,4096,8,'uniform'),
        (4,2048,8,'uniform'),(2,4096,22,'uniform'),(2,2048,32,'uniform'),(2,4096,128,'uniform'),(4,4096,8,'random'),(8,4096,8,'short')]
if mode=='width':
    suite+=[(2,1024,22,'uniform'),(2,4096,22,'uniform'),(2,2048,32,'uniform'),(2,4096,128,'uniform'),(8,4096,8,'short')]
if mode=='views':
    suite=[(4,4096,8,layout) for layout in ('mixed','short','uniform')]+[(4,1024,22,'uniform')]
if mode=='store':
    suite.extend([(4,4096,8,'random'),(2,2048,16,'uniform'),(2,4096,128,'uniform')])
if os.getenv('FAST_SUITE'):suite=suite[:2]+suite[3:6]
with torch.cuda.stream(torch.cuda.Stream()):
    for t in suite:capture(*t)
print('DONE')
