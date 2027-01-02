"""Summarize two alternating A/B runs. Input times are CUDA-event milliseconds per replay."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def load_run(path):
    samples, dq = {}, []
    for line in path.read_text().splitlines():
        if line.startswith("DATA "):
            _, shape, raw = line.split(maxsplit=2)
            samples[shape] = json.loads(raw)
        elif line.startswith("CHECK "):
            err = json.loads(line.split(maxsplit=3)[3])
            assert all(v == 0 for i, v in enumerate(err) if i != 1)
            dq.append(err[1])
    assert len(samples) == 10 and len(dq) == 12
    print(path.stem, "max_relative_dQ", max(dq))
    return samples


def pairs(shape):
    dims, layout = shape.split("_")
    b, s, h = map(int, dims.split("x"))
    if layout == "uniform":
        lengths = [s]*b
    elif layout == "tails":
        lengths = [700,500,400,300,196,1000,600,300,100]*b
    else:
        assert layout in ("short", "large")
        lengths = [64]*(b*s//64)
    assert sum(lengths) == b*s
    return sum(n*(n+1)//2 for n in lengths)*h


def summarize(root):
    a, b = [load_run(root/(name+".txt")) for name in ("automatic","repeat")]
    assert a.keys() == b.keys()
    for suffix in ("f","fb"):
        print("phase",suffix,"ms per replay, time saved in %, wins, effective TFLOP/s")
        for shape in a:
            rows = []
            for run in (a,b):
                old, new = [run[shape][tag+"_"+suffix] for tag in ("old","new")]
                assert len(old) == len(new) == 21
                t0, t1 = median(old), median(new)
                wins = sum(x > y for x,y in zip(old,new))
                # Matmul FLOPs for valid causal pairs only. Backward recomputes QK.
                work = pairs(shape) * 2 * (192+128 if suffix == "f" else 4*192+3*128)
                rows.append(f"{t0:.5f} {t1:.5f} {100*(1-t1/t0):.2f} {wins}/21 {work/t1/1.e9:.2f}")
            print(shape,*rows,sep=" | ")
    for name in ("automatic","repeat","layer","model"):
        path = root/(name+"_power.csv")
        if path.exists():
            with path.open() as f:
                data = list(csv.reader(f))[1:]
            active = [row for row in data if len(row) == 6 and row[4].strip().isdigit() and float(row[4]) >= 90]
            if active:
                power = [float(row[1]) for row in active]
                print(name,"busy samples",len(active),"W median/max",median(power),max(power),
                      "SM MHz median",median(float(row[3]) for row in active))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
