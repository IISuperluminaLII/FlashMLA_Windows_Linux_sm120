"""Alternate two WSL builds on asymmetric dense attention with the authors' lengths."""
import gc
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
from statistics import median
import sys

import torch
import flash_mla.flash_mla_interface as fi

props = torch.cuda.get_device_properties(0)
assert torch.cuda.device_count() == 1 and "RTX PRO 6000 Blackwell" in props.name
candidate = fi.flash_mla_cuda
path = next((Path(sys.argv[1]) / "flash_mla").glob("cuda_sm120.*so"))
spec = importlib.util.spec_from_file_location("control.cuda_sm120", str(path))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
print(props, "base", base.__file__, "candidate", candidate.__file__)
assert base is not candidate
installed = not getattr(base, "__sm120_native_stats__", False)
print("Installed control", installed)
knobs = {"FWD_MMA_CFG": 11, "BWD_MMA_CFG": 9, "VARLEN_GRID": 1, "FWD_MMA": 1, "BWD_MMA": 1}


def select(module):
    for key, value in knobs.items():
        key = "FLASH_MLA_SM120_" + key
        if installed and module is base:
            os.environ[key] = str(value)
        else:
            os.environ.pop(key, None)
    fi.flash_mla_cuda = module


sweep = "--sweep" in sys.argv
rounds = 7 if sweep else 11
rng = random.Random(193)


def case(s, d, h, causal):
    torch.manual_seed(0)
    random.seed(0)
    qlens = [max(int(random.normalvariate(s, s/2)), 1) for _ in range(2)]
    klens = [max(int(random.normalvariate(s, s/2)), n) for n in qlens]
    cq, ck = [torch.tensor([0, *itertools.accumulate(ns)], device="cuda", dtype=torch.int32)
              for ns in (qlens, klens)]
    print("CASE", s, d, h, causal, qlens, klens, flush=True)
    q, k, v, dy = [torch.randn(n, h, w, device="cuda", dtype=torch.bfloat16).mul_(0.1)
                   for n, w in ((sum(qlens), d), (sum(klens), d), (sum(klens), 128), (sum(qlens), 128))]
    for t in [q, k, v]:
        t.requires_grad_(True)

    def forward():
        return fi.flash_attn_varlen_func(q, k, v, cq, ck, max(qlens), max(klens),
                                        softmax_scale=(d+100)**-0.5, causal=causal)

    def train():
        y, l = forward()
        return y, l, *torch.autograd.grad(y, (q, k, v), dy)

    def capture(fn):
        for _ in range(2):
            fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            result = fn()
        g.replay()
        return g, result

    def timing(g):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(2 if s <= 2048 else 1):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / (2 if s <= 2048 else 1)

    torch.cuda.reset_peak_memory_stats()
    select(base)
    graphs = {key: capture(fn) for key, fn in [('base_f', forward), ('base_fb', train)]}
    ref = graphs['base_fb'][1]
    for x in ref:
        assert torch.isfinite(x).all()
    for width in ([1, 2, 4, 8, 16, 32, 64] if sweep else [None]):
        if width and (width >= h or h % width):
            continue
        if width:
            os.environ["EXPERIMENT"] = str(width)
        select(candidate)
        graphs["new_f"] = capture(forward)
        graphs["new_fb"] = capture(train)
        got = graphs['new_fb'][1]
        for j, (x, y) in enumerate(zip(ref, got)):
            if j == 2:
                # Bound temporary memory even at 8192 tokens.
                sums = torch.zeros(2, device='cuda')
                for u, z in zip(x.split(256), y.split(256)):
                    sums[0] += (u.float() - z.float()).square().sum()
                    sums[1] += u.float().square().sum()
                rel = (sums[0] / sums[1]).sqrt().item()
                assert rel < .002, rel
            else:
                assert torch.equal(x, y), j
        keys = list(graphs)
        data = {k: [] for k in keys}
        for i in range(rounds + 1):
            rng.shuffle(keys)
            for key in keys:
                t = timing(graphs[key][0])
                if i:
                    data[key].append(t)
        print('DATA', s, d, h, int(causal), width, json.dumps(data), flush=True)
        for phase in ('f', 'fb'):
            a, b = data["base_"+phase], data["new_"+phase]
            print('MEDIAN', s, d, h, int(causal), width, phase, round(median(a), 5), round(median(b), 5),
                  round(100*(1-median(b)/median(a)), 2), sum(t>u for t,u in zip(a,b)), "rel_dq", rel, flush=True)
        del got, graphs["new_f"], graphs["new_fb"]
    print("peak GPU MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


if sweep:
    cases = [(4096, 192, 128, True), (2048, 192, 64, True), (1024, 192, 128, True),
             (4096, 192, 32, True), (4096, 192, 8, True), (4096, 128, 128, False)]
else:
    cases = [(s, d, 128, causal) for s, d, causal in itertools.product([4096,8192], [192,128], [True,False])]
    cases += [(2048,192,64,True), (1024,192,128,True), (4096,192,32,True), (4096,192,8,True)]
with torch.cuda.stream(torch.cuda.Stream()):
    for shape in cases:
        case(*shape)
        gc.collect()
        torch.cuda.empty_cache()
print("DONE")
