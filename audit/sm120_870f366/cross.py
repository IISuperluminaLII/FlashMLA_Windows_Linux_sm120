"""Compare the patched extension to saved tensors from the installed binary."""
import sys,os,torch,random,itertools
from pathlib import Path
from flash_mla.flash_mla_interface import flash_attn_varlen_func as fn
import flash_mla.cuda_sm120 as ext
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print(ext.__file__,torch.cuda.get_device_properties(0))
rng=random.Random(133)
torch.manual_seed(12)
root=Path(sys.argv[2])
root.mkdir(exist_ok=True)
for i,count in enumerate([1,3,31,32,33,63,127,255,256,257,383,384,511,512,513,768,960,1023,1024,1025,1536]):
    lens=[rng.choice([1,15,31,32,33,63,64,65,100,127,128,129,221]) if j<75 else 0 for j in range(count)]
    rng.shuffle(lens)
    if i==0: lens=[257]
    klens=[l+(rng.randint(0,25) if l and i%2 else 0) for l in lens]
    def cu(ls):return torch.tensor([0]+list(itertools.accumulate(ls)),device='cuda',dtype=torch.int32)
    dim=128 if i%3==1 else 192
    q,k,v,g=[torch.randn(sum(ls),3,d,device='cuda',dtype=torch.bfloat16).mul_(0.5).requires_grad_(j!=3) for j,(ls,d) in enumerate([(lens,dim),(klens,dim),(klens,128),(lens,128)])]
    y,l=fn(q,k,v,cu(lens),cu(klens),max(lens),max(klens),causal=i%4!=1)
    result=[a.detach().cpu() for a in (y,l,*torch.autograd.grad(y,(q,k,v),g))]
    assert all(torch.isfinite(a).all() for a in result)
    f=root/f'{i}.pt'
    if sys.argv[1]=='save':torch.save(result,f)
    else:
        ref=torch.load(f,weights_only=True)
        for j,(a,b) in enumerate(zip(ref,result)):
            if j!=2:assert torch.equal(a,b),(i,j)
            else:
                r=(a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-10)
                print('OK',count,'D',dim,'dq_rel',r.item())
                assert r<0.002
print('DONE')
