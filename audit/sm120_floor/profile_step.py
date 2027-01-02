"""SM120 single-step probe. Pass --trace for per-launch CUDA event data."""
import os,sys,torch,tempfile,json,itertools
from flash_mla import flash_attn_varlen_func as flash
import flash_mla.cuda_sm120 as ext
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print(torch.cuda.get_device_properties(0),ext.__file__,flush=True)
torch.manual_seed(27)
def bench(b,s,h,layout):
    sizes = {'mixed':[700,500,400,300,196,1000,600,300,100]*b+[0]*(87*b),
              'short':[64]*(64*b)+[0]*(32*b),'uniform':[s]*b}[layout]
    q,k,v,d=[torch.randn(b*s,h,w,device='cuda',dtype=torch.bfloat16).mul_(0.5).requires_grad_(j<3)
             for j,w in enumerate((192,192,128,128))]
    cu = torch.tensor([0]+list(itertools.accumulate(sizes)),device='cuda',dtype=torch.int32)
    def run():
        y,l = flash(q,k,v,cu,cu,s,s,causal=True)
        return torch.autograd.grad(y,(q,k,v),d)
    print('CASE',b,s,h,layout)
    if '--trace' not in sys.argv:
        run()
        torch.cuda.synchronize()
        return
    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(4):run()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()): out=run()
        for _ in range(20):g.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(15):g.replay()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as t:
            prof.export_chrome_trace(t+'/trace.json')
            import statistics as st
            kernels=[e for e in json.load(open(t+'/trace.json'))['traceEvents'] if e.get('cat') in ('kernel','gpu_memset','gpu_memcpy')]
            kernels.sort(key=lambda e:e['ts'])
            n=len(kernels)//15
            for i in range(n):
                part=kernels[i::n]
                k=part[0]
                name=k['name'].split('(')[0].split('::')[-1]
                a=k['args']
                print(round(st.median(e['dur'] for e in part),3), 'us', name[:78], a.get('grid'),a.get('block'),a.get('registers per thread'),a.get('shared memory'))
if '--trace' in sys.argv:
    for case in [(4,4096,8,'mixed'),(8,4096,8,'short'),(8,4096,8,'uniform'),(4,1024,22,'uniform')]:bench(*case)
else: bench(4,4096,8,'mixed' if '--mixed' in sys.argv else 'uniform')
print('DONE')
