"""Time FlashMLA during the real 150BLLM eager harness, without changing its sources."""
from collections import defaultdict
from functools import wraps
import hashlib
from pathlib import Path
import runpy
from statistics import median
import sys

import torch

audit = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(audit))
import duo

props = torch.cuda.get_device_properties(0)
assert torch.cuda.device_count() == 1 and str(props.uuid) == "8458a740-0aea-740f-c13c-18b24003ad3b"
print("IN MODEL", props)
for mod in (duo.installed, duo.auto):
    path = Path(mod.__file__)
    print("EXTENSION", path, hashlib.sha256(path.read_bytes()).hexdigest())

# Pre-create events outside the measured steps. Collect their times only at the end.
events = [torch.cuda.Event(enable_timing=True) for _ in range(4096)]
for event in events:
    event.record()
torch.cuda.synchronize()
pool = iter(events)
steps = []
select_original = duo.settings


def select(name):
    select_original(name)
    steps.append((name, defaultdict(list)))


def meter(function, phase):
    @wraps(function)
    def call(*args, **kwargs):
        if not steps:
            return function(*args, **kwargs)
        start, end = next(pool), next(pool)
        start.record()
        result = function(*args, **kwargs)
        end.record()
        steps[-1][1][phase].append((start, end))
        return result
    return call


# Wrap both Python and native entry points to separate layout work from the C++ calls.
duo.settings = select
for direction, key in (("forward", "fwd"), ("backward", "bwd")):
    name = "_flash_attn_varlen_" + direction
    setattr(duo.fi, name, meter(getattr(duo.fi, name), direction))
    for mod in (duo.installed, duo.auto):
        name = "dense_prefill_" + key
        setattr(mod, name, meter(getattr(mod, name), key))

runpy.run_path(str(audit / "model.py"), run_name="__main__")
torch.cuda.synchronize()
assert len(steps) == 48
measures = []
for i in range(16):
    batch = {}
    for name, records in steps[3*i:3*i+3]:
        times = {k: [a.elapsed_time(b) for a,b in pairs] for k,pairs in records.items()}
        print("EVENTS", i, name, times)
        assert set(times) >= {"fwd", "bwd"}
        assert all(len(t) == 7 and min(t)>0 for t in times.values())
        row = {k: sum(t) for k,t in times.items()}
        row["native"] = row["fwd"] + row["bwd"]
        if "forward" in row and "backward" in row:
            row["interface"] = row["forward"] + row["backward"]
        batch[name] = row
    assert set(batch) == {"old", "auto", "repeat"}
    if i >= 3:
        measures.append(batch)
for phase in measures[0]["old"]:
    a, b, c = [[m[name][phase] for m in measures] for name in ("old", "auto", "repeat")]
    print("FLASHMLA", phase, "old/auto/repeat ms", *(round(median(t),5) for t in (a,b,c)),
          "saved %", round(100*(1-median(b)/median(a)),3),
          "wins", sum(x>y for x,y in zip(a,b)), "of", len(a),
          "median paired ms", round(median(x-y for x,y in zip(a,b)),5),
          "old repeat jitter ms", round(median(abs(x-z) for x,z in zip(a,c)),5))
print("IN MODEL DONE")
