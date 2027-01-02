"""Event-timed sustained references on the selected GPU, without changing power or clock settings."""
import time,torch,statistics as st,json
p=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in p.name
print(p,torch.__version__,torch.version.cuda,flush=True)
torch.manual_seed(159)
def burst(name, fn, work, repeats, unit, seconds=4):
    for _ in range(8):fn()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
    torch.cuda.synchronize()
    start=time.time()
    vals=[]
    while time.time()-start < seconds:
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for i in range(repeats):g.replay()
        b.record()
        b.synchronize()
        vals.append(a.elapsed_time(b)/repeats)
    stable=vals[len(vals)//3:]
    med=st.median(stable)
    print('SAMPLES',name,start,time.time(),repeats,json.dumps(vals),flush=True)
    print('MEDIAN',name,len(stable),'bursts',med,'ms',work/(med*1e-3)/1e12,unit,flush=True)
with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
    n=8192
    x,y,z=[torch.randn((n,n),device='cuda',dtype=torch.bfloat16) for i in range(3)]
    burst('bf16_gemm',lambda:torch.mm(x,y,out=z),2*n**3,18,'TFLOP/s')
    assert torch.isfinite(z).all()
    a=torch.randn(256*1024*1024,device='cuda',dtype=torch.float32)
    b=torch.empty_like(a)
    burst('device_copy',lambda:b.copy_(a),2*a.numel()*a.element_size(),28,'TB/s')
    assert torch.equal(a,b)
print('DONE')
