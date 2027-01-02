"""Run original SM100 test cases for the authors' grouped-query forward."""
import sys, torch, traceback
import flash_mla.cuda_sm120 as ext
import test_fmha_sm100 as t
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print(torch.cuda.get_device_properties(0),ext.__file__)
torch.set_default_dtype(torch.bfloat16)
torch.set_default_device(torch.device("cuda:0"))
torch.cuda.set_device(torch.device("cuda:0"))
torch.set_float32_matmul_precision("high")
t.h,t.h_k=32,4
bad=good=0
for s in [int(a) for a in sys.argv[1:]]:
    for varlen in (False,True):
        for d in (128,192):
            for causal in (False,True):
                try:
                    t.test_flash_attention(2,s,s,varlen,32,4,d,128,causal,0,False,True)
                    good+=1
                except AssertionError:
                    traceback.print_exc()
                    bad+=1
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                print('RUNNING',good,bad,flush=True)
print('RESULT',good,bad)
sys.exit(bool(bad))
