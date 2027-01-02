"""Full-depth eager Numbat A/B with synthetic weights and batches. No optimizer or checkpoint I/O."""
import os,sys,random,time,statistics as st
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]/'audit_numbat2b/flashmla_packed'))
import gpu_step_bench as bench
import torch
import flash_mla.cuda_sm120 as ext
from duo import settings
from src.model.deepseek_v3_model import DeepSeekV3Model
from src.model.packed_flash import packed_flash_overflow
from argparse import Namespace
assert torch.cuda.device_count()==1 and 'RTX PRO 6000 Blackwell' in torch.cuda.get_device_name()
print('EXT',ext.__file__,torch.cuda.get_device_properties(0))
torch.manual_seed(0)
cfg=bench.build_cfg(Namespace(variant='flash',k=None,grid=None,layers=0))
# Construct the synthetic parameters directly on the selected GPU. Host RAM is capped.
config=bench.lib.create_model_config(cfg,device='cuda')
with torch.device('cuda'):
    model=DeepSeekV3Model(config).to('cuda').to(torch.bfloat16).train()
torch.cuda.empty_cache()
print("INIT_PEAK_MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
assert model._packed_flash_active
print('PARAMS',sum(p.numel() for p in model.parameters()))
rows=bench.Rows(None,cfg['model']['vocab_size'])
B,S=4,4096
rng=random.Random(556)
pairs=[]
errors={"repeat":[],"auto":[]}
layers=[m for m in model.modules() if type(m).__name__=='MLAAttention']
assert layers
print('MLA_LAYERS',len(layers),'parameters',sum(p.numel() for m in layers for p in m.parameters()))
layer_errors={name:[[] for _ in layers] for name in errors}
p=next(p for p in layers[0].parameters() if p.ndim==2)
for i in range(16):
    b=rows.batch(B,S,True)
    assert not packed_flash_overflow(b['sequence_ids'],96)
    data={k:v.cuda() for k,v in b.items() if torch.is_tensor(v)}
    ms={}
    order=['auto','old','repeat']
    rng.shuffle(order)
    state=torch.cuda.get_rng_state()
    outputs={}
    snapshots={}
    for name in order:
        settings(name)
        torch.cuda.set_rng_state(state)
        torch.cuda.synchronize()
        t=time.perf_counter()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(input_ids=data['input_ids'],labels=data['labels'],attention_mask=None,seq_idx=data['sequence_ids'],cu_seqlens_q=data['cu'],cu_seqlens_k=data['cu'],max_seqlen_q=S,max_seqlen_k=S)
        loss=out['loss']+0
        loss.backward()
        torch.cuda.synchronize()
        ms[name]=(time.perf_counter()-t)*1000
        assert torch.isfinite(loss) and torch.isfinite(p.grad).all()
        outputs[name]=(loss.item(),p.grad.float().clone())
        del out,loss
        # Preserve all MLA gradients outside timed work, in their original dtype.
        snapshots[name]=[{k:t.grad.detach().clone() for k,t in layer.named_parameters()
                          if t.grad is not None} for layer in layers]
    loss_prev,grad_prev=outputs['old']
    err={}
    for name in ['repeat','auto']:
        score,grad=outputs[name]
        r=((grad_prev-grad).norm()/grad_prev.norm().clamp_min(1e-10)).item()
        assert abs(score-loss_prev)<1e-4
        err[name]=r
        errors[name].append(r)
        per_layer=[]
        for ref,other in zip(snapshots['old'],snapshots[name]):
            assert ref and ref.keys()==other.keys()
            den=sum(v.float().square().sum() for v in ref.values())
            num=sum((v.float()-other[k].float()).square().sum() for k,v in ref.items())
            per_layer.append((num/den.clamp_min(1e-20)).sqrt())
        rel=torch.stack(per_layer)
        assert torch.isfinite(rel).all()
        for values,value in zip(layer_errors[name],rel.tolist()):
            values.append(value)
        print("MLA_GRAD",i,name,rel.tolist(),flush=True)
    if i==0:
        print("MLA_GRAD_TENSORS",[len(x) for x in snapshots["old"]])
    del snapshots
    print(i,ms,'losses',[outputs[k][0] for k in ('old','repeat','auto')],'relative grad diff',err,flush=True)
    if i>=3:pairs.append([ms['old'],ms['auto'],ms['repeat']])
for key,a in errors.items():
    print('GRAD',key,'median',st.median(a),'max',max(a),'over 1%',sum(v>=0.01 for v in a))
    print('MLA_AGGREGATE',key,'layer medians',list(map(st.median,layer_errors[key])),
          'maximum',max(map(max,layer_errors[key])))
print('MEDIANS',list(map(st.median,zip(*pairs))),'wins',sum(a>b for a,b,c in pairs),'median paired savings ms',st.median(a-b for a,b,c in pairs),'baseline jitter',st.median(abs(a-c) for a,b,c in pairs))
print('PEAK_MiB',torch.cuda.max_memory_allocated()/2**20)
print('DONE')
