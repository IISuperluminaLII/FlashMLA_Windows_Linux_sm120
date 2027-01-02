"""Check uniform forward replay logs and print percentages. Positive means slower."""
import json
from pathlib import Path
from statistics import median
import sys


for name in sys.argv[1:]:
    log = Path(name).read_text().splitlines()
    assert "DONE" in log and sum(line.startswith('EQUAL output and LSE') for line in log)==6
    trials = {int(s): json.loads(vals) for _,s,vals in (
        line.split(" ",2) for line in log if line.startswith("DATA "))}
    assert set(trials)==set(range(42,48))
    print(Path(name).name,"pairs per comparison",len(trials)*41)
    for key,ref in [("new","old"),("repeat","old"),("rect","old"),("rect","new")]:
        if key not in trials[42]:
            continue
        paired = []
        ratios = []
        for t in trials.values():
            assert len(t[key])==len(t[ref])==41 and min(t[key]+t[ref])>0
            paired.extend(100*(a/b-1) for a,b in zip(t[key],t[ref]))
            ratios.append(100*(median(t[key])/median(t[ref])-1))
        print(key,"vs",ref,"seed overhead % min/median/max",*(round(v,4) for v in (min(ratios),median(ratios),max(ratios))),
              "paired % median/MAD",round(median(paired),4),round(median(abs(p-median(paired)) for p in paired),4),
              "wins",sum(x<0 for x in paired))
