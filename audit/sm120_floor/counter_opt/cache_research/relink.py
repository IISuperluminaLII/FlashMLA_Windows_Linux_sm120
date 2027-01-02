"""Build only the changed CUDA translation units against the 18321a7 WSL snapshot."""
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ref = Path(os.environ["REF"])
root = Path(os.environ["FMLA_ROOT"])
out = Path(os.environ["P"]) / sys.argv[1]
assert sys.argv[1].isalnum()
out.mkdir()
shutil.copytree(root/"flash_mla",out/"flash_mla",ignore=shutil.ignore_patterns("*.so","*.pyd","__pycache__"))
ninja, = (ref/"build").glob("temp.*/build.ninja")
flags = dict(line.split(" = ",1) for line in ninja.read_text().splitlines() if " = " in line)
link = shlex.split(next(line for line in (ref/"build.log").read_text().splitlines()
                        if line.startswith("g++ ") and " -shared " in line))
assert link[-2]=="-o" and sum(t.endswith('.o') for t in link)==9
link[-1]=str(out/"flash_mla"/Path(link[-1]).name)
rel=Path("csrc/sm120/prefill/dense")
(out/rel).mkdir(parents=True)
commands=[]
for direction in ("fwd","bwd"):
    source=rel / f"fmha_cutlass_{direction}_sm120.cu"
    current = root / source
    included=rel/f"fmha_{direction}_mma_sm120.cuh"
    shutil.copyfile(root/included,out/included)
    print("HEADER",included,hashlib.sha256((out/included).read_bytes()).hexdigest())
    obj=source.with_suffix(".o").name
    path=out/source.name
    shutil.copyfile(current,path)
    print("SOURCE",source,hashlib.sha256(path.read_bytes()).hexdigest())
    link[link.index(str(ninja.parent/source.with_suffix(".o")))]=str(out/obj)
    cmd=[flags["nvcc"],"-I"+str(out/"csrc"),"-I"+str(ref/rel),*shlex.split(flags["cuda_cflags"]),"-c",str(path),"-o",str(out/obj),
         *shlex.split(flags["cuda_post_cflags"])]
    commands.append(cmd)
    print(shlex.join(cmd))
with ThreadPoolExecutor(max_workers=1 if sys.argv[1]=="checked" else 2) as pool:
    jobs=[pool.submit(subprocess.run,cmd,cwd=out,check=True) for cmd in commands]
    for job in jobs: job.result()
print(shlex.join(link))
subprocess.run(link,cwd=out,check=True)
print("BUILT",link[-1],hashlib.sha256(Path(link[-1]).read_bytes()).hexdigest())
