"""Read Nsight Compute raw base units for both dense kernels. No external packages."""
import csv
from pathlib import Path
import sys


def rows(folder, shape, version):
    stem = folder / f"{shape}_{version}"
    log = stem.with_suffix(".txt").read_text()
    assert "\nDONE\n" in log and "8458a740-0aea-740f-c13c-18b24003ad3b" in log
    hashes = (Path(__file__).parent / "results/v14/binaries.txt").read_text().splitlines()
    assert hashes[int(version=="v14")].split()[0] in log
    with stem.with_suffix(".csv").open(newline="") as f:
        reader = csv.reader(f)
        headers = next(r for r in reader if r and r[0]=="ID")
        units = dict(zip(headers,next(reader)))
        assert all(units[k]=="byte" for k in ["dram__bytes_op_read.sum","dram__bytes_op_write.sum","lts__t_bytes.sum"])
        records = [dict(zip(headers,r)) for r in reader if r and r[0].isdigit()]
    assert len(records)==2
    for d, name in zip(records, ("fwd","bwd")):
        assert f"fmha_{name}_mma" in d["Kernel Name"] and "tma_kernel" in d["Kernel Name"]
        yield d


stalls = ["barrier","long_scoreboard","short_scoreboard","wait","math_pipe_throttle",
          "mio_throttle","not_selected","no_instruction"]
print("shape build dir grid DRAM_read_MiB DRAM_write_MiB L2_MiB L2_hit% DRAM% tensor% occupancy% issue% eligible_per_cycle_SMSP conflicts_ld conflicts_st",
      *(s+"%" for s in stalls))
for shape in ("uniform","unequal","mixed"):
    for version in ("installed","v14"):
        for direction,row in zip(("F","B"),rows(Path(sys.argv[1]),shape,version),strict=True):
            def get(k):
                return float(row[k])
            def pct(k):
                return round(100*get("smsp__warps_issue_stalled_"+k+".sum")/get("smsp__warps_active.sum"),2)
            print(shape,version,direction,row["Grid Size"].replace(" ",""),
                  *(round(get(m)/2**20,2) for m in ["dram__bytes_op_read.sum","dram__bytes_op_write.sum","lts__t_bytes.sum"]),
                  get("lts__t_sector_hit_rate.pct"),get("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                  get("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
                  get("sm__warps_active.avg.pct_of_peak_sustained_active"),
                  get("smsp__issue_active.avg.pct_of_peak_sustained_active"),
                  get("smsp__warps_eligible.avg.per_cycle_active"),
                  *(int(get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_"+op+".sum")) for op in ["ld","st"]),
                  *map(pct,stalls))
