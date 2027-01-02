"""Count static instruction sites in the SM120 causal 192/128 code, never dynamic events."""
from collections import Counter
import re
import subprocess
import sys
from pathlib import Path

def kernel(symbol):
    if not re.search(r"fmha_(fwd_mma_tma|bwd_mma_dkdv_tma)_kernelILi192ELi128ELb1ELi(9|11)E",symbol):
        return False
    return True

def collect(extension):
    print("BINARY",extension)
    target = None
    opcodes = Counter()
    def emit():
        if target:
            print("KERNEL",subprocess.check_output(["c++filt",target],text=True).strip().split("(")[0])
            print("STATIC",sum(opcodes.values()), " ".join(f"{op}={opcodes[op]}" for op in sorted(opcodes)))
    with subprocess.Popen(["cuobjdump","--dump-sass",str(extension)],stdout=subprocess.PIPE,text=True) as proc:
        for line in proc.stdout:
            if "Function :" in line:
                emit()
                opcodes.clear()
                name=line.split()[-1]
                target=name if kernel(name) else None
            elif target:
                mat=re.match(r"\s*/\*[0-9a-fA-F]+\*/\s*(?:@\S+\s+)?([A-Z0-9_]+)",line)
                if mat:
                    opcodes[mat.group(1)] += 1
        emit()
        if proc.wait():
            raise RuntimeError("cuobjdump failed")

for path in sys.argv[1:]:
    collect(next((Path(path)/"flash_mla").glob("cuda_sm120.*so")))
