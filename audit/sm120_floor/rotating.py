"""Rotate eight separate packed batches, each with its own input storage and layout."""
import itertools
import json
import random
import statistics
import torch
from duo import settings
import flash_mla.flash_mla_interface as fi


def measure(batch):
    length, heads = 4096, 8
    n = batch*length
    rng = random.Random(192+batch)
    graphs = {"old": [], "auto": []}
    errors = []
    inputs = []
    for index in range(8):
        lengths = []
        for _ in range(batch):
            left = length
            while left:
                take = min(left, rng.randint(64, 1200))
                lengths.append(take)
                left -= take
        lengths += [0]*(96*batch-len(lengths))
        rng.shuffle(lengths)
        cu = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device="cuda")
        q,k,v,dy = [torch.empty(n,heads,d,dtype=torch.bfloat16,device="cuda")
                    .normal_(std=.5).requires_grad_(i<3) for i,d in enumerate([192,192,128,128])]
        inputs.append((q,k,v,dy,cu))

        def step():
            out, lse = fi.flash_attn_varlen_func(q,k,v,cu,cu,length,length,causal=True)
            return out,lse,*torch.autograd.grad(out,(q,k,v),dy)

        saved = {}
        for key in graphs:
            settings(key)
            for _ in range(3):
                step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                saved[key] = step()
            g.replay()
            graphs[key].append(g)
        for j,(old,new) in enumerate(zip(saved["old"],saved["auto"])):
            assert torch.isfinite(old).all() and torch.isfinite(new).all()
            if j == 2:
                rel = ((old.float()-new.float()).norm()/old.float().norm()).item()
                assert rel < .002
                errors.append(rel)
            else:
                assert torch.equal(old,new), (batch,index,j)
    samples = {k:[] for k in graphs}
    for i in range(30):
        keys = list(graphs)
        rng.shuffle(keys)
        order = list(range(8))
        rng.shuffle(order)
        for key in keys:
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(2):
                for j in order:
                    graphs[key][j].replay()
            end.record()
            end.synchronize()
            if i>=5:
                samples[key].append(start.elapsed_time(end)/16)
    a,b = [statistics.median(samples[key]) for key in ("old","auto")]
    print("DATA",batch,json.dumps(samples))
    print("MEDIAN",batch,"ms",a,b,"saved_pct",100*(1-b/a),
          "wins",sum(x>y for x,y in zip(samples["old"],samples["auto"])),
          "of",len(samples["old"]),"max_rel_dq",max(errors),flush=True)


assert torch.cuda.device_count()==1 and "RTX PRO 6000 Blackwell" in torch.cuda.get_device_name()
print(torch.cuda.get_device_properties(0))
torch.manual_seed(799)
with torch.cuda.stream(torch.cuda.Stream()):
    for b in (4,8):
        measure(b)
print("DONE")
