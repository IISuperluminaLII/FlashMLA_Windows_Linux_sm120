"""Verify the final run offline, including reported paired timings and guard logs."""
import ast
from pathlib import Path
import re
from statistics import median
import sys

root = Path(sys.argv[1])
def log(name):
    return (root/("checked_"+name+".txt")).read_text()


assert "PASS unset, explicit 0/0, 0/unset, unset/0, 11/9" in log("default")
assert "AssertionError: ('fmha_fwd_mma_tma_kernel', 11)" in (root/"red_119.txt").read_text()
print("Dispatch verified in five fresh processes at both widths.")
for tier in ("unset","legacy"):
    assert "RESULT 133 passed 0 failed" in log(tier+"_suite")
    assert log(tier+"_limits").count("PASS ")==8
    assert "PASS layouts 5" in log(tier+"_layouts")
    fp64=log(tier+"_fp64")
    assert fp64.count(" 12 /12 ")==2 and "FAILED CHECKS 0" in fp64
    errors=[ast.literal_eval(s.split("dK dV ")[1]) for s in log(tier+"_layouts").splitlines() if s.startswith("MATCH ")]
    assert len(errors)==5
    print(tier,"133 dense, 8 limits, 24 FP64 unequal, 5 layouts. Maximum layout relative L2 by O LSE dQ dK dV",
          *("%.7g"%max(x) for x in zip(*errors)))
assert log("compare").endswith("PASS\n")
for line in log("compare").splitlines():
    if " equal " in line: print(line.partition(" equal ")[0],"equal")
assert "RESULT 18 0" in (root/"author/author.txt").read_text()
assert "RESULT 16 0" in (root/"author/author_gqa.txt").read_text()
assert (root/"author/ref8k.txt").read_text().count("PASS ")==8
assert (root/"kernels.txt").read_text().count("executable sections, changed 0")==4
print("Author runs on 9b14e4e0 and GPU code identity with e977e7bd and 18321a7 verified.")
for experiment,rounds,num in [("timing",21,5),("padding",31,3)]:
    table=log(experiment)
    assert table.endswith("DONE\n")
    rows=[line.split(" ",3) for line in table.splitlines() if line.startswith("SAMPLES ")]
    assert len(rows)==num
    print(experiment,"case, paired wins, median ms by build, percent time saved against first build")
    for _,case,reps,data in rows:
        times=ast.literal_eval(data)
        assert all(len(v)==rounds and min(v)>0 for v in times.values())
        ref=next(iter(times.values()))
        wins=sum(a>b for a,b in zip(ref,times["checked"]))
        ms={k:median(v) for k,v in times.items()}
        saved=100*(1-ms["checked"]/median(ref))
        print(case,wins,"/",rounds,{k:round(v,6) for k,v in ms.items()},round(saved,3))
        assert f"checked {round(ms['checked'],6)} saved {round(saved,3)} wins {wins} / {rounds}" in table
for name in ("repeat","fixed"):
    assert log(name).endswith("DONE\n")
samples=[]
for p in [root/"checked_build.txt",*root.glob("checked_*_memory.txt")]:
    rows=[tuple(map(int,m)) for m in re.findall(r"^20\S+ (\d+) (\d+) (\d+) (\d+)$",p.read_text(),re.M)]
    assert rows and rows[0][0]>=40960,p
    samples.extend(rows)
win,wsl,current,peak=zip(*samples)
assert min(win)>=24576 and min(wsl)>=16384 and max(peak)<16384
print("Samples",len(win),"minimum Windows and WSL MiB free",min(win),min(wsl),"peak group MiB",max(peak))
print("PASS")
