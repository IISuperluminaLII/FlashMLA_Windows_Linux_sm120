"""Combine the three fresh per-process captures and check their identities."""
from pathlib import Path
from statistics import median
import sys

folder = Path(sys.argv[1])
batches = [(f/"summary.txt").read_text().strip().splitlines() for f in (folder,folder/"run2",folder/"run3")]
assert all(len(b)==13 and b[0]==batches[0][0] for b in batches)
print(batches[0][0])
for triple in list(zip(*batches,strict=True))[1:]:
    rows = [line.split() for line in triple]
    assert all(r[:4]==rows[0][:4] for r in rows)
    print(*rows[0][:4],*(median(map(float,col)) for col in list(zip(*rows,strict=True))[4:]))
