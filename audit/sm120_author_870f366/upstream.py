import os, sys,traceback
from pathlib import Path
import torch, flash_mla.cuda_sm120 as ext
import test_fmha_sm100 as t
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name(0)
print('DEVICE', torch.cuda.get_device_properties(0), 'EXT', ext.__file__)
torch.set_default_dtype(torch.bfloat16)
torch.set_default_device(torch.device("cuda:0"))
torch.cuda.set_device(torch.device("cuda:0"))
torch.set_float32_matmul_precision("high")
ok=bad=0
for b,s,h,d,causal,varlen,correct in (
    [(b,s,h,192,True,False,True) for b,s,h in [(4,1024,22),(8,4096,8)]] +
    [(2,s,128,d,c,v,s==4096) for s in [4096,8192] for v in (False,True)
     for d in (128,192) for c in (False,True)]):
    t.h=t.h_k=h
    try:
        t.test_flash_attention(b,s,s,varlen,h,h,d,128,causal,0,True,correct)
        ok+=1
    except AssertionError:
        traceback.print_exc()
        bad+=1
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print('RUNNING',ok,bad,flush=True)
print('RESULT',ok,bad)
sys.exit(bool(bad))
