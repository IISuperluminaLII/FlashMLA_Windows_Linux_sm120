"""Summarize valid main-kernel captures for the final pair. Use CUDA events for latency."""
import csv
from pathlib import Path
from statistics import median
import sys

root=Path(__file__).resolve().parent
base=Path(sys.argv[1])
candidate=sys.argv[2]
step = sys.argv[3:] == ["step"]
hashes={"v14":(root.parent/"results/v14/binaries.txt").read_text().splitlines()[1].split()[0],
        candidate:next(line.split()[-1] for line in (root/f"results/{candidate}_build_guard.txt").read_text().splitlines() if line.startswith("BUILT "))}
moments=["barrier","short_scoreboard","long_scoreboard","math_pipe_throttle","wait","mio_throttle"]
def get(folder,shape,version):
    stem=folder/f"{shape}_{version}"
    logs=stem.with_suffix(".txt").read_text()
    assert hashes[version] in logs and "8458a740-0aea-740f-c13c-18b24003ad3b" in logs
    assert "settings {}" in logs and "\nDONE\n" in logs and f"PROFILE {shape}" in logs
    with stem.with_suffix(".csv").open(newline="") as fh:
        rows=csv.reader(fh)
        head=next(line for line in rows if line and line[0]=='ID')
        units=dict(zip(head,next(rows)))
        assert units["lts__t_bytes.sum"]=="byte"
        kernels=[dict(zip(head,line)) for line in rows if line and line[0].isdigit()]
    names=["fwd_mma_tma_kernel","bwd_mma_dkdv_tma_kernel"]
    if step:
        names += ["bwd_mma_delta_kernel","bwd_mma_dq_zero_kernel","dq_store_192"]
    assert len(kernels)==len(names), [k["Kernel Name"] for k in kernels]
    for name in names:
        k, = [k for k in kernels if "fmha_"+name in k["Kernel Name"]]
        def value(key):
            return float(k[key])
        yield [k["Grid Size"].replace(" ",""),*(value(key)/2**20 for key in ("dram__bytes_op_read.sum","dram__bytes_op_write.sum","lts__t_bytes.sum")),
               value("lts__t_sector_hit_rate.pct"),value("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
               value("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
               value("sm__warps_active.avg.pct_of_peak_sustained_active"),
               value("smsp__issue_active.avg.pct_of_peak_sustained_active"),value("smsp__warps_eligible.avg.per_cycle_active"),
               *(100*value(f"smsp__warps_issue_stalled_{s}.sum")/value("smsp__warps_active.sum") for s in moments),
               *(value("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_"+op+".sum") for op in ("ld","st"))]

print("shape build dir grid DRAMread_MiB DRAMwrite_MiB L2_MiB L2hit% DRAM% tensor% occupancy% issue% eligible",*(m+"%" for m in moments),"bank_ld bank_st")
for shape in (("mixed","short") if step else ("uniform","mixed","unequal","scattered")):
    for build in hashes:
        folders=[base/str(n) for n in (1,2,3)]
        if base.resolve()==root/"results/counters" and not step and build=="v14" and shape!="scattered":
            folders[1:]=[root.parent/"results/counters"/f"run{n}" for n in (2,3)]
        trials=[list(get(f,shape,build)) for f in folders]
        phases = ("F","B","delta","zero","store") if step else ("F","B")
        for phase,values in zip(phases,zip(*trials,strict=True),strict=True):
            grids,*columns=zip(*values,strict=True)
            assert len(set(grids))==1
            print(shape,build,phase,grids[0],*(round(median(column),2) for column in columns))
