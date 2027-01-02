"""Paired replay on 150BLLM's real Numbat MLA layer. Run from FlashMLA."""
import os,sys,time,statistics as st,random,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]/'audit_numbat2b/flashmla_packed'))
import gpu_step_bench as bench
import torch
import flash_mla.cuda_sm120 as ext
from src.model.deepseek_v3_model import DeepSeekV3Model
from src.model.packed_flash import build_packed_flash_cu_seqlens
from argparse import Namespace
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('EXT',ext.__file__,torch.cuda.get_device_properties(0))
torch.manual_seed(778)
cfg=bench.build_cfg(Namespace(variant="flash",k=None,grid=None,layers=2))
model=DeepSeekV3Model(bench.lib.create_model_config(cfg,device="cuda")).to('cuda').to(torch.bfloat16).train()
layer=next(m for m in model.modules() if type(m).__name__=="MLAAttention")
print("DIRECT",layer.impl._flash_varlen_direct,layer.impl.use_flash_mla)
assert layer.impl.use_flash_mla and layer.impl._flash_varlen_direct
rows=bench.Rows(None,cfg['model']['vocab_size'])
B,S=4,4096
dev='cuda'
x=torch.randn(S,B,1024,dtype=torch.bfloat16,device=dev,requires_grad=True)
dy=torch.randn_like(x)
def test():
    sid=rows.batch(B,S,True)['sequence_ids'].to(dev)
    m=layer
    if 'compile' in sys.argv:
        m=torch.compile(layer,fullgraph=True,mode='default',dynamic=False)
    def train():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cu,_=build_packed_flash_cu_seqlens(sid,96)
            y=m(x,cu_seqlens_q=cu,cu_seqlens_k=cu,max_seqlen_q=S,max_seqlen_k=S,use_cache=False).hidden_states
        return (y,)+torch.autograd.grad(y,(x,*m.parameters()),dy,allow_unused=True)
    for i in range(4): train()
    graphs={}
    for name in ('old','scan'):
        if name=='scan': os.environ['FLASH_MLA_AUDIT_SCAN']='1'
        else: os.environ.pop('FLASH_MLA_AUDIT_SCAN',None)
        for i in range(2): train()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            outs=train()
        graphs[name]=g,outs
    values={k:[] for k in graphs}
    rng=random.Random(938)
    for i in range(23):
        sid.copy_(rows.batch(B,S,True)['sequence_ids'].to(dev))
        names=list(graphs)
        rng.shuffle(names)
        for name in names:
            g,_=graphs[name]
            g.replay()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10): g.replay()
            end.record()
            end.synchronize()
            if i>=2: values[name].append(start.elapsed_time(end)/10)
        if i in [0,5,22]:
            err=[]
            for x1,x2 in zip(graphs['old'][1],graphs['scan'][1]):
                if x1 is None and x2 is None:continue
                r=((x1.float()-x2.float()).norm()/x1.float().norm().clamp_min(1e-9)).item()
                err.append(r)
            print('CHECK',i,err)
            assert err[0]==0 and all(r < 0.01 for r in err)
    print('DATA',json.dumps(values))
    a,b=values.values()
    print('MEDIAN',st.median(a),st.median(b),'wins',sum(x>y for x,y in zip(a,b)),flush=True)
with torch.cuda.stream(torch.cuda.Stream()):
    test()
print("DONE")
