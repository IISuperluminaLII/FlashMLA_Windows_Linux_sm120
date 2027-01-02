"""Focused shape, mask and replay checks for the SM120 counter-guided changes."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tests"))
from sm120_dense_regressions import numerical, boundaries, rand, fi, check_close

assert torch.cuda.device_count()==1
prop=torch.cuda.get_device_properties(0)
assert str(prop.uuid)=="8458a740-0aea-740f-c13c-18b24003ad3b"
print(prop, fi.flash_mla_cuda.__file__)
torch.manual_seed(11957)
torch.set_float32_matmul_precision("highest")


def padded(sizes, gaps):
    return [x for n in sizes for x in [n]+[0]*gaps]


def singleton(d, causal):
    # For one key the exact softmax is one, and dQ and dK are zero.
    # Relative error against a zero reference is undefined.
    q,k,v=[rand(1,1,w).requires_grad_() for w in (d,d,128)]
    dy=rand(1,1,128)
    cu=boundaries([1])
    y,l=fi.flash_attn_varlen_func(q,k,v,cu,cu,1,1,causal=causal)
    dq,dk,dv=torch.autograd.grad(y,(q,k,v),dy)
    torch.testing.assert_close(l, (q.float()*k.float()).sum(-1)*d**-.5, atol=3e-5, rtol=2e-5)
    assert torch.equal(y,v) and torch.equal(dy,dv)
    print("SINGLETON",d,causal,"abs max dQ,dK",dq.abs().max().item(),dk.abs().max().item())
    for grad in (dq,dk):
        torch.testing.assert_close(grad, torch.zeros_like(grad),atol=1e-6,rtol=0)


def graph_test(d, heads, shared=False):
    # Same buffers, three different sets of populated slots.
    qa=[31,32,33,64,65,129]
    ka=[32,31,65,33,64,131]
    if shared:
        qa=[63,64,65,95,96,97,129,0,0,0]
        ka=qa
    cq=boundaries(padded(qa,194))
    ck=cq if shared else boundaries(padded(ka,194))
    q,k,v=[rand(n,heads,w).requires_grad_() for n,w in
           [(sum(qa),d),(sum(ka),d),(sum(ka),128)]]
    dy=rand(len(q),heads,128)
    def step(a,b):
        y,l=fi.flash_attn_varlen_func(q,k,v,a,b,512,512,causal=True)
        return y,l,*torch.autograd.grad(y,(q,k,v),dy)

    for _ in range(3): step(cq,ck)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        out=step(cq,ck)
    original=qa
    for offset in (0,85,194):
        if shared:
            # Force the dQ workspace through used -> all-direct -> used.
            qa=[64]*9+[33] if offset==85 else original[::-1] if offset else original
            assert sum(qa)==len(q)
            ka=qa
        else:
            qa=qa[1:]+qa[:1]
            ka=ka[-1:]+ka[:-1]
        def distribute(sizes):
            buf=padded(sizes,194)
            return boundaries([0]*offset + buf[:len(buf)-offset])
        cq.copy_(distribute(qa))
        if not shared:
            ck.copy_(distribute(ka))
        g.replay()
        ref=step(boundaries(qa),boundaries(ka))
        for i,(a,b) in enumerate(zip(out,ref,strict=True)):
            if i==2:
                check_close(a,b)
            else:
                torch.testing.assert_close(a,b,atol=0,rtol=0)
    print("REPLAY",d,heads,"3/3","shared" if shared else "distinct")


with torch.cuda.stream(torch.cuda.Stream()):
    if "--shared" in sys.argv:
        for lengths in (padded([63,64,65,95,96,97,129],194),[31,32,63,64]):
            numerical(192,3,3,lengths,lengths,True,share=True)
        graph_test(192,3,shared=True)
        torch.cuda.synchronize()
        print("PASS shared numerical 2 graph replays 3")
        sys.exit(0)
    count=0
    for d in (128,192):
        for causal in (True,False):
            for gap in (0,31,259):
                a=[1,31,32,33,63,64,65,129]
                b=[129,33,31,32,64,63,65,1]
                numerical(d,3,3,padded(a,gap),padded(b,gap),causal)
                count+=1
            # Uniform bound wins despite nonuniform last tiles.
            numerical(d,3,3,[127,128,125],[131,132,135],causal)
            count+=1
            singleton(d,causal)
            count+=1
            for ql,kl in (([257,129],[259,130]), ([319],[513])):
                numerical(d,1,1,ql,kl,causal)
                count+=1
        graph_test(d,3)
    if "--small" not in sys.argv:
        # Keep the full FP32 reference small while testing the wide 16/32 head schedules.
        for n in (1920,1921,2048,4096,4097,4225):
            numerical(192,32,32,[n],[129],True)
            count+=1
        # Causal tails with distinct Q and KV lengths.
        numerical(192,3,3,[256,257,259],[128,193,256],True)
        count+=1
    torch.cuda.synchronize()
    print("PASS numerical",count,"graph replays 6")
