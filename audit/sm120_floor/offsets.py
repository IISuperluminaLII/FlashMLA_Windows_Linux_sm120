"""Check real tensor offsets on both sides of 2**31, without allocating a host reference."""
import torch
import flash_mla.flash_mla_interface as fi

assert torch.cuda.device_count() == 1 and "RTX PRO 6000 Blackwell" in torch.cuda.get_device_name()
assert torch.cuda.mem_get_info()[0] >= (68 << 30)
print(torch.cuda.get_device_properties(0), fi.flash_mla_cuda.__file__, flush=True)
torch.manual_seed(930)
b, s, h = 2049, 256, 32
cu = torch.arange(b+1, dtype=torch.int32, device="cuda") * s
q, k, v = [torch.empty(b*s,h,d, dtype=torch.bfloat16, device="cuda").normal_(std=.5)
           for d in (192,192,128)]
assert min(x.numel() for x in (q,k,v)) > 2**31
print("ELEMENTS", *(x.numel() for x in (q,k,v)), flush=True)

def evaluate(q,k,v,cu):
    y,l = fi.flash_attn_varlen_func(q,k,v,cu,cu,s,s,causal=True)
    # Nonzero upstream gradient without another 4 GiB allocation.
    g = fi._flash_attn_varlen_backward(y,q,k,v,y,l,cu,cu,s,s,causal=True)
    return y,l,*g

all_docs = evaluate(q,k,v,cu)
torch.cuda.synchronize()
for i in (0,1364,1365,1366,2047,2048):
    rows = slice(i*s,(i+1)*s)
    ref = evaluate(q[rows],k[rows],v[rows],cu[:2])
    for j,(x,y) in enumerate(zip(all_docs,ref)):
        actual=x[rows]
        assert torch.isfinite(actual).all()
        if j==2:
            err = (actual.float()-y.float()).norm()/y.float().norm()
            assert err < 2.e-4, (i,j,err)
        else:
            assert torch.equal(actual,y), (i,j)
    print("PASS",i, float(err),flush=True)
print("peak_gpu_GiB",torch.cuda.max_memory_allocated()/2**30)
print("DONE")
