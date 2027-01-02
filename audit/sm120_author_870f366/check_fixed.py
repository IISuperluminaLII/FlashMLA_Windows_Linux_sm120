"""SM120 fixed-length backward must cover all KV rows and agree with the same
boundaries in varlen mode. Run in the 150BLLM environment on the PRO 6000.
"""
import sys
import torch
import flash_mla.flash_mla_interface as fi

def relative_l2(got, ref):
    return ((got.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12)).item()

def check(batch, sq, sk, heads, width, causal):
    q, k, v, do = [torch.randn(batch * s, heads, d, device='cuda', dtype=torch.bfloat16)*0.5
                   for s,d in ((sq,width),(sk,width),(sk,128),(sq,128))]
    cq = torch.arange(batch+1, device='cuda', dtype=torch.int32)*sq
    ck = torch.arange(batch+1, device='cuda', dtype=torch.int32)*sk
    def run(var):
        kw = dict(causal=causal, is_varlen=var, softmax_scale=width**-0.5)
        o,l = fi.flash_attn_varlen_func(q,k,v,cq,ck,sq,sk,**kw)
        buffers = [torch.full_like(t,float('nan')) for t in (q,k,v)]
        dq,dk,dv = fi._flash_attn_varlen_backward(do,q,k,v,o,l,cq,ck,sq,sk,*buffers,**kw)
        return o,l,dq,dk,dv
    ref = run(True)
    fixed = run(False)
    assert all(torch.isfinite(x).all() for x in ref)
    def empty_rows(t):
        return torch.isnan(t).flatten(1).all(1).view(batch,sk).sum(1).tolist()
    nk, nv = empty_rows(fixed[3]), empty_rows(fixed[4])
    eq = [torch.equal(x,y) for x,y in zip(fixed,ref)]
    dq_err = relative_l2(fixed[2],ref[2])
    good = eq[0] and eq[1] and eq[3] and eq[4] and dq_err < .002
    print("PASS" if good else "FAIL", batch,sq,sk,heads,width,int(causal),
          "unwritten_dK",nk,"unwritten_dV",nv,"dq_rel",dq_err,flush=True)
    return good

if __name__ == '__main__':
    assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name(0)
    print('EXT',fi.flash_mla_cuda.__file__,torch.cuda.get_device_properties(0))
    torch.manual_seed(1229)
    cases=[(1,129,129,3,192,True),(2,128,128,4,128,True),(3,67,67,2,192,False),
           (3,48,193,3,192,True),(4,1024,1024,22,192,True),(8,4096,4096,8,192,True)]
    passed=sum(check(*case) for case in cases)
    print('RESULT',passed,'/',len(cases))
    sys.exit(passed!=len(cases))

