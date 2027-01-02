"""GQA forward, tails, empty keys and unequal lengths. Timed fallback uses correct grouping."""
import os, sys, itertools, random, statistics as st, math
import torch
import flash_mla.cuda_sm120 as ext
from flash_mla import flash_attn_varlen_func as flash
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('EXT',ext.__file__,torch.cuda.get_device_properties(0))
torch.manual_seed(33)
def cu(lens):
    return torch.tensor([0]+list(itertools.accumulate(lens)),device='cuda',dtype=torch.int32)
def data(n,h,d):
    return torch.randn(n,h,d,device='cuda',dtype=torch.bfloat16)*0.5
def check(d,h,hk,causal,ql,kl):
    q,k,v=data(sum(ql),h,d),data(sum(kl),hk,d),data(sum(kl),hk,128)
    out,lse=flash(q,k,v,cu(ql),cu(kl),max(ql),max(kl),causal=causal,is_varlen=True)
    ok=True
    for x,y,z,o,l in zip(q.split(ql),k.split(kl),v.split(kl),out.split(ql),lse.split(ql)):
        m,n=x.size(0),y.size(0)
        if m==0:continue
        scores=x.float().transpose(0,1) @ y.float().repeat_interleave(h//hk,dim=1).permute(1,2,0)/math.sqrt(d)
        if causal:
            mask=torch.ones(m,n,device='cuda',dtype=torch.bool).triu(n-m+1)
            scores.masked_fill_(mask,-torch.inf)
        ref_l=scores.logsumexp(2).T
        ref_o=(scores.softmax(2).nan_to_num() @ z.float().repeat_interleave(h//hk,dim=1).transpose(0,1)).transpose(0,1)
        if not torch.allclose(o.float(),ref_o,atol=.003,rtol=.02) or not torch.allclose(l,ref_l,atol=5e-5,rtol=1e-5):
            print('ERROR',d,h,hk,causal,m,n,'output',(o.float()-ref_o).abs().max().item(),'lse',l[0,0].item(),ref_l[0,0].item())
            ok=False
    return ok

def timed():
    b,s,h,hk,d=2,4096,32,4,192
    q,key,v=data(b*s,h,d),data(b*s,hk,d),data(b*s,hk,128)
    c=cu([s]*b)
    def call():return flash(q,key,v,c,c,s,s,causal=True,is_varlen=True)
    r=random.Random(35)
    keys=['fallback','native']
    times={k:[] for k in keys}
    def setkey(k):os.environ['FLASH_MLA_SM120_GQA_TMA']='1' if k=='native' else '0'
    outputs={}
    for k in keys:
        setkey(k)
        for i in range(5):outputs[k]=call()
        torch.cuda.synchronize()
    for x,y in zip(outputs['fallback'],outputs['native']):
        err=((x.float()-y.float()).norm()/x.float().norm()).item()
        print('REL',err)
        assert err<.005
    for i in range(15):
        r.shuffle(keys)
        for k in keys:
            setkey(k)
            n=2 if k=='fallback' else 20
            call()
            u,w=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            u.record()
            for _ in range(n):call()
            w.record()
            w.synchronize()
            times[k].append(u.elapsed_time(w)/n)
    print('DATA',times)
    a,b=map(st.median,(times['fallback'],times['native']))
    print('MEDIANS',a,b,'factor',a/b)

fail=good=0
for flag in (['1','0'] if 'compare' in sys.argv else ['default']):
    if flag!='default':os.environ['FLASH_MLA_SM120_GQA_TMA']=flag
    print('variant',flag)
    for d in (128,192):
        for h,hk in ((6,2),(8,1),(32,4)):
            for causal in (True,False):
                for ql,kl in (([129,0,31,193],[67,0,132,195]),([38,126,0,13,0],[0,126,30,15,0]),([40],[0])):
                    if check(d,h,hk,causal,ql,kl): good+=1
                    else:fail+=1
print('RESULT',good,fail)
if 'compare' in sys.argv: timed()
sys.exit(fail>0)
