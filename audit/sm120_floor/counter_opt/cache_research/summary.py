"""Summarize Nsight application replays. Each capture counts as one observation."""
import csv
import re
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
samples = {}
n = len(sys.argv[2:])
assert n > 0
for prefix in sys.argv[2:]:
    with (root/(prefix+".csv")).open() as f:
        rows = csv.reader(f)
        h = next(r for r in rows if r and r[0] == "ID")
        units = dict(zip(h,next(rows),strict=True))
        rows = [dict(zip(h,r,strict=True)) for r in rows if r and r[0].isdigit()]
    log = (root/(prefix+".txt")).read_text()
    assert "8458a740-0aea-740f-c13c-18b24003ad3b" in log
    tags = re.findall(r"^IDENTICAL (\w+) (\w+\.\d+)\s*$", log, re.M)
    order = tags[:len(rows)]
    passes = len(re.findall(r"^DONE$",log,re.M))
    assert len(set(order)) == len(rows) and passes and tags == order * passes, (prefix, len(rows),len(tags),passes)
    assert units["lts__t_bytes.sum.per_second"]=="byte/s" and units["lts__t_bytes.sum"]=="byte"
    print(prefix, len(rows), "launches", passes, "passes")
    for i, (tag,row) in enumerate(zip(order,rows,strict=True)):
        assert int(row["ID"]) == i and row["CC"]=="12.0"
        assert "fmha_fwd_mma_tma_kernel<192, 128, 1, 11," in row["Kernel Name"]
        def v(k):
            return float(row[k])
        samples.setdefault(tag,[]).append((
            v("lts__t_sector_hit_rate.pct"),v("lts__t_sector_op_read_hit_rate.pct"),
            v("lts__throughput.avg.pct_of_peak_sustained_elapsed"),v("lts__t_bytes.sum.per_second")/1e12,
            v("lts__t_bytes.sum")/2**20,v("dram__bytes_op_read.sum")/2**20,v("dram__bytes_op_write.sum")/2**20,
            v("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
            100*v("smsp__warps_issue_stalled_long_scoreboard.sum")/v("smsp__warps_active.sum"),
            int(row["sm__inst_executed_pipe_tensor.sum"])))
print("shape mode L2hit% readhit% L2peak% TB/s L2MiB readMiB writeMiB tensor% long% tensorInstructions")
for (shape,mode),rows in samples.items():
    assert len(rows)==n
    ref = samples[shape,"s2.0"]
    assert all(r[-1] == ref[0][-1] for r in rows), (shape,mode,rows[-1][-1],ref[0][-1])
    print(shape,mode,*("%.2f"%median(a) for a in list(zip(*rows))[:-1]),rows[0][-1])
