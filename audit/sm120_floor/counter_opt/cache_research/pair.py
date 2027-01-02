"""Use the previous paired CUDA-graph harness with the checked S2 build as control."""
from pathlib import Path
import os
import hashlib

p = Path(__file__).resolve().parents[1]
control = Path(os.environ["J"]) / "counter_opt/s2/flash_mla"
so, = control.glob("cuda_sm120.*so")
assert hashlib.sha256(so.read_bytes()).hexdigest() == "0a6a6f18fdc07fdbcf5d53fe8d1348ded485c4f3677f19553e428f34bb68003b"
src = (p / "bench.py").read_text()
assert src.count('"v14/flash_mla"') == 1
src = src.replace('"v14/flash_mla"', '"counter_opt/s2/flash_mla"')
src = src.replace('with torch.cuda.stream(torch.cuda.Stream()):', '''
if os.getenv('SHAPES')=='research':
    suite=[(4,4096,8,'mixed'),(8,4096,8,'mixed'),(4,4096,8,'random'),(8,4096,8,'short'),
           (4,1024,22,'uniform'),(8,4096,8,'uniform'),(2,4096,128,'uniform'),
           (1,8192,128,'uniform'),(2,4096,128,'unequal')]
with torch.cuda.stream(torch.cuda.Stream()):''')
exec(compile(src, str(p/"bench.py"), "exec"), {"__name__":"__main__"})
