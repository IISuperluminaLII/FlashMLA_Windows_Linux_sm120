"""Check V14/S2 vs two additional graph captures across allocator positions."""
from pathlib import Path
import json
from statistics import median
import sys

lines = Path(sys.argv[1]).read_text().splitlines()
assert "DONE" in lines and sum(s.startswith("MATCH ") for s in lines)==48
positions = [s.split()[1:] for s in lines if s.startswith("CAPTURE ")]
data = [s.split(" ",3) for s in lines if s.startswith("DATA ")]
assert len(positions) == len(data) == 16
print("tag capture_index V14_us S2_us saved_% A_A_% B_B_% first_last_%")
for b in (4,8):
    results = []
    for order, (_,tag,reps,raw) in zip(positions,data,strict=True):
        assert order[0] == tag
        if not tag.startswith(f"short-{b}x"):
            continue
        x = json.loads(raw)
        assert set(order[2:]) == set(x) and int(reps)==10
        assert all(len(t)==31 and min(t)>0 for t in x.values())
        m = {k:median(v)*1000 for k,v in x.items()}
        a = (m["ref"]+m["ref_repeat"])/2
        c = (m["0"]+m["new_repeat"])/2
        result = [a,c,100*(1-c/a),100*abs(1-m["ref_repeat"]/m["ref"]),
                  100*abs(1-m["new_repeat"]/m["0"]),100*(1-m[order[-1]]/m[order[2]])]
        results.append(result)
        print(tag, order[1], *(round(v,4) for v in result))
    assert len(results)==8
    print("MEDIAN",b,*(round(median(col),4) for col in zip(*results)),
          "positive means time saved, A_A and B_B absolute")
