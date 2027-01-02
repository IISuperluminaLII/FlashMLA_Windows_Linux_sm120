"""Numerically check the eight large cases omitted by the authors' FP32 branch.

Use the authors' seed, distributions, shape, scale, mask, SDPA function and
tolerances. Split only the independent heads of the reference. Run the full
128-head SM120 forward and backward together before examining the results.
"""
import itertools,random,time
import torch
import flash_mla.cuda_sm120 as ext
from flash_mla import flash_attn_varlen_func as flash
import test_fmha_sm100 as authors
from lib import check_is_allclose
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('EXT',ext.__file__,torch.cuda.get_device_properties(0))
torch.set_default_dtype(torch.bfloat16)
torch.set_default_device('cuda:0')
torch.set_float32_matmul_precision("high")
authors.h=authors.h_k=128

def check(d,causal,varlen):
    torch.manual_seed(0)
    random.seed(0)
    ql=kl=[8192]*2
    if varlen:
        ql=[int(max(random.normalvariate(8192,4096),1)) for _ in range(2)]
        kl=[int(max(random.normalvariate(8192,4096),n)) for n in ql]
    def cu(l):return torch.tensor([0]+list(itertools.accumulate(l)),dtype=torch.int32)
    scale=(d+100)**(-0.5)
    q,k,v,dy=[(torch.randn(n,128,w)/10).requires_grad_(i<3) for i,(n,w) in
              enumerate([(sum(ql),d),(sum(kl),d),(sum(kl),128),(sum(ql),128)])]
    y,l=flash(q,k,v,cu(ql),cu(kl),max(ql),max(kl),softmax_scale=scale,causal=causal,is_varlen=varlen)
    got=(y.detach(),l.detach(),*torch.autograd.grad(y,(q,k,v),dy))
    ref=[torch.empty_like(t) for t in got]
    a=b=0
    for m,n in zip(ql,kl):
        bias=authors.get_attn_bias(m,n,causal,0)
        for h in range(0,128,8):
            iq=(slice(a,a+m),slice(h,h+8))
            ik=(slice(b,b+n),slice(h,h+8))
            x,z,u=[t[key].detach().contiguous().requires_grad_() for t,key in ((q,iq),(k,ik),(v,ik))]
            o,logp=authors.sdpa(x,z,u,bias,scale)
            ref[0][iq]=o.detach().transpose(0,1)
            ref[1][iq]=logp.detach().T
            gx,gz,gu=torch.autograd.grad(o,(x,z,u),dy[iq].transpose(0,1))
            ref[2][iq]=gx
            ref[3][ik]=gz
            ref[4][ik]=gu
            del o,logp,x,z,u,gx,gz,gu
        a+=m
        b+=n
        del bias
    errors=[]
    for name,x,z in zip(('out','lse','dq','dk','dv'),got,ref):
        assert torch.isfinite(x).all() and torch.isfinite(z).all()
        errors.append(((x.float()-z.float()).norm()/z.float().norm().clamp_min(1e-8)).item())
        if name=='lse':
            assert check_is_allclose(name,x,z,abs_tol=1e-6,rel_tol=2.01/65536)
        else:
            assert check_is_allclose(name,x,z,abs_tol=1e-3,rel_tol=8.01/128,cos_diff_tol=7e-6)
    print('PASS',d,causal,varlen,ql,kl,'rel_l2',errors,'peak_GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
for varlen,d,causal in itertools.product((False,True),(128,192),(False,True)):
    torch.cuda.reset_peak_memory_stats()
    print('CHECK',d,causal,varlen,flush=True)
    check(d,causal,varlen)
    torch.cuda.empty_cache()
print('DONE')
