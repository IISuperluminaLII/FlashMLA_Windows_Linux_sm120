import json, os, sys, random, statistics as st, itertools, time
import torch
import torch.nn.functional as F
import flash_mla.cuda_sm120 as ext
from flash_mla.flash_mla_interface import flash_attn_varlen_func as flash
p=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in p.name and (p.major,p.minor)==(12,0)
print(p, torch.__version__, ext.__file__,flush=True)
torch.manual_seed(9983)
rng=random.Random(17)
mode=sys.argv[1]
print(mode, {k:v for k,v in os.environ.items() if k.startswith("FLASH_MLA")})
def settings(name):
    for k in ('ORDER','SCAN'):
        key='FLASH_MLA_AUDIT_'+k
        os.environ.pop(key,None)
        if name=='new': os.environ[key]='1'

def capture(fn):
    for i in range(4): result=fn()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        result=fn()
    g.replay()
    return g,result

def trial(B,S,H,packed):
    N=B*S
    shape=f"{B}x{S}x{H}_"+packed
    seg=[S]*B
    if packed=='tails': seg=[700,500,400,300,196,1000,600,300,100]*B
    if packed=='short': seg=[64]*(N//64)
    if packed!='uniform': seg += [0]*(B*96-len(seg))
    assert sum(seg)==N
    cu=torch.tensor([0]+list(itertools.accumulate(seg)),device='cuda',dtype=torch.int32)
    q,k,v,do=[torch.randn(N,H,d,device='cuda',dtype=torch.bfloat16).mul_(0.5).requires_grad_(i<3) for i,d in enumerate([192,192,128,128])]
    def run(kind,fwd):
        if kind in ('sdpa','pad'):
            a,b,c=(t.view(B,S,H,-1).transpose(1,2) for t in (q,k,v))
            if kind=='pad': c=F.pad(c,(0,64))
            y=F.scaled_dot_product_attention(a,b,c,is_causal=True)[...,:128].transpose(1,2).reshape(N,H,128)
            return (y,)+torch.autograd.grad(y,(q,k,v),do)
        y,l=flash(q,k,v,cu,cu,S,S,causal=True,is_varlen=True)
        if fwd: return y,l
        return (y,)+torch.autograd.grad(y,(q,k,v),do)+(l,)
    kinds=['old']
    if mode=='compare': kinds.append('new')
    if mode=='installed' and packed=='uniform' and B in (4,8) and (S,H) in [(1024,22),(4096,8)]: kinds+=['sdpa','pad']
    graphs={}
    for kind in kinds:
        settings(kind)
        for fwd in ([True,False] if kind in ['old','new'] else [False]):
            key=kind+('_f' if fwd else '_fb')
            graphs[key]=capture(lambda:run(kind,fwd))
    def verify():
        for kind in kinds[1:]:
            ref=graphs['old_fb'][1]
            got=graphs[kind+'_fb'][1]
            rel=[]
            for i,(x,y) in enumerate(zip(ref,got)):
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                r=((x.float()-y.float()).norm()/x.float().norm().clamp_min(1e-10)).item()
                rel.append(r)
                if kind=='new' and i!=1: assert torch.equal(x,y),(shape,i,r)
                assert r < (0.002 if kind=='new' else 0.02),(shape,i,r)
            print('CHECK',shape,kind,rel,flush=True)
    verify()
    if packed=='tails' and mode=='compare':
        # replay with changed segment lengths, incl. interior zero-length documents
        cu.copy_(torch.tensor([0]+list(itertools.accumulate(seg[::-1])),device='cuda',dtype=torch.int32))
        for g,_ in graphs.values(): g.replay()
        verify()
        cu.copy_(torch.tensor([0]+list(itertools.accumulate(seg)),device='cuda',dtype=torch.int32))
    reps=12 if S*B<=16384 or packed!='uniform' else 5
    def timing(key,n):
        g=graphs[key][0]
        for i in range(2):g.replay()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n):g.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/n
    keys=list(graphs)
    for _ in range(2):
        for key in keys: timing(key,reps)
    vals={k:[] for k in keys}
    for i in range(21):
        rng.shuffle(keys)
        for key in keys: vals[key].append(timing(key,reps))
    print('DATA',shape,json.dumps(vals),flush=True)
    print('MEDIAN',shape,{k:round(st.median(t),5) for k,t in vals.items()},flush=True)
    if mode=='compare':
        for suffix in ('_f','_fb'):
            a,b=vals['old'+suffix],vals['new'+suffix]
            print('PAIRS',shape,suffix,sum(x>y for x,y in zip(a,b)),round(100*(1-st.median(b)/st.median(a)),2),flush=True)
    if mode=='power' and packed=='uniform':
        for suffix in ('_fb','_f'):
            print('START',shape,suffix,time.time(),flush=True)
            ts=time.perf_counter()
            while time.perf_counter()-ts<6: t=timing('old'+suffix,80)
            print('STOP',shape,suffix,time.time(),t,flush=True)
with torch.cuda.stream(torch.cuda.Stream()):
    for b,s,h,layout in [(4,1024,22,'uniform'),(8,4096,8,'uniform'),(4,4096,8,'uniform'),(4,4096,8,'tails'),(8,4096,8,'tails'),(4,4096,8,'short'),(8,4096,8,'short'),(16,1024,8,'uniform')]:
        trial(b,s,h,layout)
        if mode=='power' and b==8: break
print('DONE')

