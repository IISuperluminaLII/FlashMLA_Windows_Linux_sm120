"""Private ablation using the preserved V14 WSL build tree. Run under guard.py."""
import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import sys

root = Path(__file__).resolve().parent
base = Path.home() / "fmla_floor_870f366"
src = base / "work"
manifest = root / "results/v14/sources.sha256"
for entry in manifest.read_text().splitlines():
    sha, name = entry.split()
    original = (root.parent.parent / name).read_bytes()
    assert hashlib.sha256(original).hexdigest() == sha
    assert original.replace(b"\r\n", b"\n") == (src / name).read_bytes().replace(b"\r\n", b"\n")

run = Path(tempfile.mkdtemp(dir=base, prefix="rect-"))
print("BUILD",run)
shutil.copytree(base/"v14"/"flash_mla",run/"flash_mla",ignore=shutil.ignore_patterns("*.so"))
rel = Path("sm120/prefill/dense")
hdr = rel / "fmha_fwd_mma_sm120.cuh"
text = (src/"csrc"/hdr).read_text()
needle = "num_heads == kv_heads && !tile_map && num_heads >= 8 &&"
assert text.count(needle)==1
(run/rel).mkdir(parents=True)
(run/hdr).write_text(text.replace(needle,needle+" num_heads < 128 &&"))
ninja = next((src/"build").glob("temp.*/build.ninja"))
flags = dict(line.split(" = ",1) for line in ninja.read_text().splitlines() if " = " in line)
obj = run / "fmha_cutlass_fwd_sm120.o"
cmd = [flags["nvcc"],"-I"+str(run),*shlex.split(flags["cuda_cflags"]),"-c",
       str(src/"csrc"/rel/"fmha_cutlass_fwd_sm120.cu"),"-o",str(obj),*shlex.split(flags["cuda_post_cflags"])]
print(shlex.join(cmd))
subprocess.run(cmd,cwd=run,check=True)
original = next(line for line in (base/"v14.log").read_text().splitlines() if line.startswith("g++ ") and " -shared " in line)
objects = [Path(arg) for arg in shlex.split(original) if arg.endswith(".o")]
assert len(objects)==9 and all(o.is_file() and o.is_relative_to(ninja.parent) for o in objects)
objects = [obj if o.name==obj.name else o for o in objects]
assert objects.count(obj)==1
lib = run/"flash_mla"/next((base/"v14/flash_mla").glob("cuda_sm120.*.so")).name
cmd = ["g++","-shared",*map(str,objects),"-L"+str(Path(sys.executable).parent.parent/"lib/python3.12/site-packages/torch/lib"),
       "-L/usr/local/cuda-13.0/lib64","-lc10","-ltorch","-ltorch_cpu","-ltorch_python","-lcudart","-lc10_cuda","-ltorch_cuda","-o",str(lib)]
print(shlex.join(cmd))
subprocess.run(cmd,cwd=run,check=True)
print("BUILT",run,hashlib.sha256(lib.read_bytes()).hexdigest())
