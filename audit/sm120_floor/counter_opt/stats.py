"""Paired per-shape CUDA-event summaries. Positive savings mean less elapsed time."""
import json
import sys
from statistics import median, quantiles
from pathlib import Path

def describe(v):
    return median(v),quantiles(v,n=20,method='inclusive')[-1]

for path in map(Path,sys.argv[1:]):
    lines=path.read_text().splitlines()
    assert "DONE" in lines and "e79562c892411fe4e23c40d73f10ff54e6795f1ca5fd178cf3e502b8bb433e33" in path.read_text()
    data=[s.split(' ',3) for s in lines if s.startswith("DATA ")]
    checks=[s for s in lines if s.startswith("MATCH ")]
    print(path.name,"cases",len(data),"max relative dQ", max(float(x.split()[-1]) for x in checks))
    print("workload candidate pairs reps ref_ms ref_p95_ms new_ms new_p95_ms saved_% paired_median_% paired_MAD_% wins")
    count=0
    for _,name,reps,raw in data:
        d=json.loads(raw)
        a=d.pop("ref")
        for key,b in d.items():
            assert min(a+b)>0 and len(a)==len(b) and len(a)>=10
            savings=[100*(1-y/x) for x,y in zip(a,b)]
            m=median(savings)
            print(name,key,len(a),reps,*(round(v,6) for v in (*describe(a),*describe(b))),
                  round(100*(1-median(b)/median(a)),3),round(m,3),round(median(abs(x-m) for x in savings),3),
                  sum(x>0 for x in savings))
            count+=1
    assert count==len(checks)
