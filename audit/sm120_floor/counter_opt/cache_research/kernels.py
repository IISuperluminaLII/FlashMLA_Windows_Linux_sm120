"""Compare executable SM120 ELF sections, excluding build paths and host bindings."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

reference = Path(os.environ["REF"])
builds = Path(os.environ["P"])
checkout = Path(os.environ["ORIGINAL_MLA"])
folder = Path("csrc/sm120/prefill/dense")
tool = Path(os.environ["CUDA_HOME"]) / "bin/cuobjdump"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def kernels(obj):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([tool, "--extract-elf", "all", obj], cwd=d, capture_output=True, check=True)
        cubin, = Path(d).glob("*.sm_120.cubin")
        elf = cubin.read_bytes()
        sections = subprocess.run(["readelf", "-WS", cubin], capture_output=True, text=True, check=True)
        code = {}
        for line in sections.stdout.splitlines():
            if ".text." not in line or "PROGBITS" not in line: continue
            parts = line.split()
            idx = parts.index("PROGBITS")
            name = parts[idx-1]
            if not name.startswith(".text."): continue
            offset, size = (int(n,16) for n in parts[idx+2:idx+4])
            assert name not in code and 0 < size <= len(elf)-offset
            code[name] = sha(elf[offset:offset+size])
        assert len(code)>25
        return code


for d in ("fwd","bwd"):
    cu = "fmha_cutlass_"+d+"_sm120.cu"
    header = "fmha_"+d+"_mma_sm120.cuh"
    for local,copy in ((checkout/folder/cu,builds/"checked"/cu),
                       (checkout/folder/header,builds/"checked"/folder/header)):
        assert local.read_bytes()==copy.read_bytes()
        print("SOURCE",local.name,sha(local.read_bytes()))
    obj = Path(cu).with_suffix(".o")
    original, = (reference/"build").glob("temp.*/"+str(folder/obj))
    control = kernels(original)
    print("18321a7",d,len(control),sha(repr(sorted(control.items())).encode()))
    for build in ("final","checked"):
        actual = kernels(builds/build/obj)
        assert set(control)==set(actual)
        diff = [name for name in control if actual[name]!=control[name]]
        print(build,d,len(actual),"executable sections, changed",len(diff),sha(repr(sorted(actual.items())).encode()))
        if diff: print("DIFF",*diff[:5])
    assert kernels(builds/"final"/obj)==kernels(builds/"checked"/obj),d

for lib in (checkout,reference,builds/"final",builds/"checked"):
    binary, = (lib/"flash_mla").glob("cuda_sm120.*so")
    print("LIB",binary,sha(binary.read_bytes()))
print("PASS")
