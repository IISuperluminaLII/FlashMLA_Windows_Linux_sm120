"""Compare racecheck site counts with static copy instructions. Instrumented PCs can differ."""
import collections
from pathlib import Path
import re
import subprocess
import sys


def normalize(s):
    s = re.sub(r"\((?:int|bool)\)|\s+", "", s)
    return s.replace("true", "1").replace("false", "0")


sites = collections.defaultdict(dict)
for line in Path(sys.argv[1]).read_text().splitlines():
    match = re.search(r"(Write|Read) access at .*?(fmha_\w+<[^>]*>).*?\+0x([0-9a-fA-F]+)", line)
    if match:
        sites[normalize(match[2])][int(match[3], 16)] = match[1]

assert sites
binary = next((Path(sys.argv[2]) / "flash_mla").glob("cuda_sm120.*so"))
print(binary)
found = set()
with subprocess.Popen(["cuobjdump", "--dump-sass", str(binary)], stdout=subprocess.PIPE, text=True) as proc:
    current = None
    for line in proc.stdout:
        if "Function :" in line:
            current = None
            if not re.search(r"fmha_(fwd_mma_tma|bwd_mma_dkdv_tma)_kernel", line):
                continue
            demangled = subprocess.check_output(["c++filt", line.split()[-1]], text=True)
            sig = re.search(r"fmha_\w+<[^>]*>", demangled)
            if sig and normalize(sig[0]) in sites:
                current = normalize(sig[0])
                found.add(current)
                writers = sorted(pc for pc, op in sites[current].items() if op == "Write")
                reads = sum(v == "Read" for v in sites[current].values())
                print(current, "reported writers", [hex(pc) for pc in writers], "unique readers", reads)
        elif current:
            ins = re.match(r"\s*/\*([0-9A-Fa-f]+)\*/\s*(.*?);", line)
            if not ins:
                continue
            pc = int(ins[1], 16)
            op = ins[2].rstrip()
            if ("_bwd_" in current and re.search(r"\bLDGSTS\.|ARRIVES\.LDGSTSBAR|\bLDGDEPBAR|\bDEPBAR|\bLDS R(?!Z)", op)
                    or "_fwd_" in current and ("BAR.SYNC" in op or "STS.128" in op and "RZ" in op)):
                print(f"  static {pc:05x} {op}")
    assert proc.wait() == 0
assert set(sites) == found, set(sites) - found
print("Kernel matches", len(found), "without assuming equality of instrumented and on-disk PCs")
