"""Build isolated test objects and link with the retained WSL reference objects."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
base = Path.home() / "fmla_floor_870f366"
src = base / "work"
manifest = root / "results/v14/sources.sha256"
for entry in manifest.read_text().splitlines():
    sha, name = entry.split()
    raw = (src/name).read_bytes().replace(b'\r\n',b'\n')
    assert sha in [hashlib.sha256(buf).hexdigest() for buf in (raw,raw.replace(b'\n',b'\r\n'))],name

stage=sys.argv[1]
assert stage.isalnum()
run = base / "counter_opt" / stage
run.mkdir(parents=True)

print("BUILD",run)
shutil.copytree(base/"v14"/"flash_mla",run/"flash_mla",ignore=shutil.ignore_patterns("*.so"))
rel = Path("sm120/prefill/dense")
(run/rel).mkdir(parents=True)
new = {}
commands = []
for kind in sys.argv[2:]:
    if ':' in kind:
        kind,prior = kind.split(':')
        obj=run.parent/prior/f'fmha_cutlass_{kind}_sm120.o'
        assert obj.is_file()
        new[obj.name]=obj
        continue
    assert kind in ('fwd','bwd')
    name=f'fmha_{kind}_mma_sm120.cuh'
    text = (src/'csrc'/rel/name).read_text()
    ns = {'text':text, 'stage':stage, 'base':base, 'run':run}
    recipe = root/'counter_opt'/f'{stage}_{kind}.py'
    exec(compile(recipe.read_text(), str(recipe), 'exec'),ns)
    assert ns['text'] != text
    (run/rel/name).write_text(ns['text'])
    obj=run/f'fmha_cutlass_{kind}_sm120.o'
    new[obj.name]=obj
    ninja = next((src/"build").glob("temp.*/build.ninja"))
    flags = dict(line.split(" = ",1) for line in ninja.read_text().splitlines() if " = " in line)
    cmd = [flags["nvcc"],"-I"+str(run),*shlex.split(flags["cuda_cflags"]),"-c",
           str(src/"csrc"/rel/f"fmha_cutlass_{kind}_sm120.cu"),"-o",str(obj),*shlex.split(flags["cuda_post_cflags"])]
    print(shlex.join(cmd))
    commands.append(cmd)
with ThreadPoolExecutor(max_workers=2) as workers:
    jobs=[workers.submit(subprocess.run, cmd, cwd=run, check=True) for cmd in commands]
    for job in jobs:
        job.result()
ninja = next((src/"build").glob("temp.*/build.ninja"))
original = next(line for line in (base/"v14.log").read_text().splitlines() if line.startswith("g++ ") and " -shared " in line)
objects = [Path(arg) for arg in shlex.split(original) if arg.endswith(".o")]
assert len(objects)==9 and all(o.is_file() and o.is_relative_to(ninja.parent) for o in objects)
objects = [new.get(o.name,o) for o in objects]
assert all(objects.count(o)==1 for o in new.values())
lib = run/"flash_mla"/next((base/"v14/flash_mla").glob("cuda_sm120.*.so")).name
cmd = ["g++","-shared",*map(str,objects),"-L"+str(Path(sys.executable).parent.parent/"lib/python3.12/site-packages/torch/lib"),
       "-L/usr/local/cuda-13.0/lib64","-lc10","-ltorch","-ltorch_cpu","-ltorch_python","-lcudart","-lc10_cuda","-ltorch_cuda","-o",str(lib)]
print(shlex.join(cmd))
subprocess.run(cmd,cwd=run,check=True)
print("BUILT",run,hashlib.sha256(lib.read_bytes()).hexdigest())
