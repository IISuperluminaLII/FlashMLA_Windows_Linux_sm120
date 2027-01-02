"""Uniform 2 x 4096 x 128 forward, plus a second installed replay or a grid control."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median, quantiles
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'sm120_author_870f366'))
from duo import settings, installed, auto, fi

props = torch.cuda.get_device_properties(0)
assert torch.cuda.device_count() == 1 and str(props.uuid) == "8458a740-0aea-740f-c13c-18b24003ad3b"
print(props)
controls = {"old": installed, "new": auto}
extra = "repeat"
if len(sys.argv) == 2:
    extra = "rect"
    path = next((Path(sys.argv[1])/"flash_mla").glob("cuda_sm120.*.so"))
    spec = importlib.util.spec_from_file_location("rect.cuda_sm120", path)
    controls[extra] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls[extra])
    assert getattr(controls[extra], "__sm120_native_stats__", False)
for lib in controls.values():
    print(lib.__file__, hashlib.sha256(Path(lib.__file__).read_bytes()).hexdigest())
assert not [k for k in os.environ if k.startswith("FLASH_MLA_SM120_") and
            k.removeprefix("FLASH_MLA_SM120_") not in ("FWD_MMA_CFG", "BWD_MMA_CFG", "FWD_MMA", "BWD_MMA", "VARLEN_GRID")]


def trial(seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cu = torch.tensor([0,4096,8192], dtype=torch.int32, device="cuda")
    q,k,v = [torch.randn(8192,128,d,device="cuda",dtype=torch.bfloat16).mul_(.5).requires_grad_()
             for d in (192,192,128)]

    def run():
        return fi.flash_attn_varlen_func(q,k,v,cu,cu,4096,4096,causal=True,is_varlen=True)

    def capture(kind):
        settings(kind)
        if kind == "rect":
            fi.flash_mla_cuda = controls[kind]
        for _ in range(5):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            data = run()
        graph.replay()
        return graph, data

    order = ["old","new",extra]
    if seed % 2:
        order.reverse()
    # Rotate all three capture positions across seeds.
    j = seed % 3
    order = order[j:] + order[:j]
    graphs = {key:capture(key) for key in order}
    for key in ("new", extra):
        for a,b in zip(graphs["old"][1],graphs[key][1],strict=True):
            assert torch.isfinite(b).all() and torch.equal(a,b)
    print("EQUAL output and LSE",seed,"capture",order)

    def measure(graph):
        for _ in range(2):
            graph.replay()
        start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(4):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/4

    times = {k:[] for k in graphs}
    for i in range(-4,41):
        rng.shuffle(order)
        for key in order:
            t = measure(graphs[key][0])
            if i >= 0:
                times[key].append(t)
    print("DATA",seed,json.dumps(times))
    for key,vals in times.items():
        p95 = quantiles(vals,n=20,method="inclusive")[-1]
        print(seed,key,"median/p95 ms",round(median(vals),6),round(p95,6))
    for key,ref in [("new","old"), (extra,"old")] + ([("rect","new")] if extra=="rect" else []):
        pct = [100*(b/a-1) for a,b in zip(times[ref],times[key])]
        print(seed,key if ref=="old" else "rect_vs_v14","overhead_pct ratio_of_medians %.4f median_paired %.4f MAD %.4f wins %d/41" %
              (100*(median(times[key])/median(times[ref])-1),median(pct),
               median(abs(x-median(pct)) for x in pct),sum(x<0 for x in pct)))


with torch.cuda.stream(torch.cuda.Stream()):
    for seed in range(42,48):
        trial(seed)
print("DONE")
