"""Validate S2's recorded counter-optimization runs, independent of PyTorch and CUDA."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=root.parents[2], help="Checkout for the historical S2 source hashes")
source = parser.parse_args().source
results = root / "results"
case = results / "s2"
uuid = "8458a740-0aea-740f-c13c-18b24003ad3b"


def read(name):
    return (case / (name + ".txt")).read_text()


def manifest(path):
    return {name: digest for digest, name in (line.split() for line in path.read_text().splitlines())}


def check_stats(names, expected_shapes, rounds, guard=False):
    wins = total = 0
    short = {}
    for name in names:
        log = (results / f"s2_{name}_guard.txt").read_text() if guard else read(name)
        assert all(token in log for token in (uuid, v14, s2, "\nDONE\n")), name
        assert len(re.findall(r"^MATCH ", log, re.M)) == expected_shapes
        data = [line for line in log.splitlines() if line.startswith("DATA ")]
        assert len(data) == expected_shapes
        for line in data:
            _, tag, reps, raw = line.split(" ", 3)
            pair = json.loads(raw)
            a, b = pair["ref"], pair["0"]
            assert int(reps) > 0 and len(a) == len(b) == rounds and min(a + b) > 0
            wins += sum(x > y for x, y in zip(a, b))
            total += rounds
            if tag.startswith("short"):
                short.setdefault(tag, []).append(100 * (1 - median(b) / median(a)))
    print(", ".join(names), "faster pairs vs V14", wins, "/", total)
    for tag, values in short.items():
        print(tag, "time saved by run (%)", *[round(x, 3) for x in values],
              "median of savings", round(median(values), 3))


old = manifest(root.parent / "results/v14/sources.sha256")
new = manifest(case / "sources.sha256")
assert old.keys() == new.keys()
changed = [p for p in old if old[p] != new[p]]
assert sorted(changed) == [f"csrc/sm120/prefill/dense/fmha_{k}_mma_sm120.cuh" for k in ("bwd", "fwd")]
for p, digest in new.items():
    assert hashlib.sha256((source / p).read_bytes()).hexdigest() == digest, p
print("Source hashes verified", len(new), "changed", *changed)
bins = manifest(case / "binaries.txt")
prior = manifest(root.parent / "results/v14/binaries.txt")
assert prior.items() <= bins.items() and len(bins) == 4
installed, v14, s2, cutlass = bins.values()
assert s2 in (results / "s2_build_guard.txt").read_text()
print("Controls and CUTLASS header match V14 manifest")
assert "TMA_RANK4 PASSED checked=54/54 failures=0" in (results / "rank4_extended_guard.txt").read_text()
assert "PASS numerical 35 graph replays 6" in read("paths")
assert "PASS shared numerical 2 graph replays 3" in read("shared")
assert "Disjoint interval checks 1184768" in read("layout") and "Wide grid inverse and edge checks passed" in read("layout")
assert "FAILED CHECKS 0 []" in read("dense_fp64") and read("dense_fp64").count("12 /12") == 2
assert "Checks passed" in read("verified")
print("54 TMA checks, 37 numerical checks, 9 graph replays, 24 unequal FP64 cases and standard suite passed")
for name in ["automatic", "repeat"]:
    data = [json.loads(line.split(" ", 2)[-1]) for line in read(name).splitlines() if line.startswith("DATA ")]
    assert len(data) == 10 and uuid in read(name) and "/counter_opt/s2/" in read(name)
    for mode in ("f", "fb"):
        pairs = [(r["old_" + mode], r["new_" + mode]) for r in data]
        assert all(len(a) == len(b) == 21 and min(a+b) > 0 for a,b in pairs)
        print(name, mode, "faster pairs vs installed", sum(x > y for a,b in pairs for x,y in zip(a,b)), "/ 210")
check_stats(["trial", "confirm"], 16, 21)
check_stats(["gaps", "gaps2"], 6, 21)
check_stats(["widegrid"], 7, 21)
check_stats(["forward"], 16, 21)
check_stats(["backward1931", "backward5501"], 16, 21, True)
check_stats(["prep" + str(k) for k in [1973,7654,4441,2173,5273]], 8, 31, True)
for stage, kernel, cfg in (("s1","fwd_mma",11),("s2","bwd_mma_dkdv",9)):
    lines = (results / (stage + "_build_guard.txt")).read_text().splitlines()
    count = 0
    for i,line in enumerate(lines):
        if "Function properties for " not in line or f"fmha_{kernel}_tma_kernelILi" not in line:
            continue
        if not re.search(rf"ILi(128|192)ELi128ELb[01]ELi{cfg}E", line):
            continue
        assert "0 bytes spill stores, 0 bytes spill loads" in lines[i+1], line
        count += 1
    assert count > 0
    print("ptxas", kernel, "CFG", cfg, count, "TMA functions without spills")
captures = (results / "counters/medians.txt").read_text().splitlines()
assert len(captures) == 17
extra = (results / "step/medians.txt").read_text().splitlines()
assert len(extra) == 21
print("Counter summary", len(captures)-1, "main and",len(extra)-1, "supporting study rows")
events = read("events")
assert all(marker in events for marker in [uuid,installed,s2,"IN MODEL DONE","FLASHMLA native"])
assert len(re.findall("^EVENTS ",events,re.M)) == 48
records = {}
for line in events.splitlines():
    if line.startswith("EVENTS "):
        _, i, name, values = line.split(" ", 3)
        row = ast.literal_eval(values)
        assert set(row) == {"forward","backward","fwd","bwd"}
        assert all(len(seq) == 7 and min(seq) > 0 for seq in row.values())
        records[int(i), name] = row
for a,b in (("forward","backward"),("fwd","bwd")):
    series = [[sum(records[i,key][a])+sum(records[i,key][b]) for i in range(3,16)]
              for key in ("old","auto","repeat")]
    print("Full model",a,b,"installed/S2/repeat ms",*[round(median(v),5) for v in series],
          "S2 wins vs installed",sum(y<x for x,y in zip(*series[:2])),"/13")
for path in ("s2_uniform_guard.txt","s2_short_guard.txt"):
    log = (results/path).read_text()
    assert uuid in log and s2 in log and "\nDONE\n" in log
assert read("uniform_summary").count("pairs per comparison 246")==1
assert read("short_control").count("MEDIAN ")==2
memory_logs = list(case.glob("*_memory.txt")) + list(results.glob("*_guard.txt"))
for group in ("counters","step","exploration"):
    memory_logs.extend((results/group).rglob("*.txt"))
samples = [list(map(int, line.split()[1:])) for f in memory_logs for line in f.read_text().splitlines()
           if re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d( \d+){4}$",line)]
win, wsl, _, peak = zip(*samples)
print("Guard samples",len(samples),"minimum free Windows / WSL (MiB)",min(win),min(wsl),"peak scope MiB",max(peak))
assert min(win) >= 24576 and min(wsl) >= 16384 and max(peak) <= 16384
print("Counter optimization checks passed")
