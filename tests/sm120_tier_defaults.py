"""Check SM120 dense MHA dispatch in fresh processes with the profiler."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run_case(fwd, bwd):
    import torch
    import flash_mla.cuda_sm120 as ext
    from flash_mla import flash_attn_varlen_func

    assert torch.cuda.get_device_capability() == (12, 0)
    prop = torch.cuda.get_device_properties(0)
    print("DEVICE", prop, "EXT", ext.__file__, flush=True)
    torch.manual_seed(917)
    cu = torch.tensor([0, 192, 512, 512], device="cuda", dtype=torch.int32)
    for width in (128, 192):
        q, k, v, dy = [torch.randn(512, 8, d, device="cuda", dtype=torch.bfloat16,
                                    requires_grad=i < 3)
                       for i, d in enumerate((width, width, 128, 128))]
        def step():
            y, lse = flash_attn_varlen_func(q, k, v, cu, cu, 512, 512, causal=True)
            return y, lse, *torch.autograd.grad(y, (q, k, v), dy)

        first = step()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            second = step()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dispatch.json"
            prof.export_chrome_trace(str(path))
            kernels = [e["name"].split("(")[0].split("::")[-1]
                       for e in json.loads(path.read_text())["traceEvents"]
                       if e.get("cat") == "kernel" and "fmha_" in e["name"]]
        print(width, "kernels", kernels, flush=True)
        f_name = "fmha_fwd_mma_tma_kernel" if fwd else "fmha_fwd_mma_kernel"
        b_name = "fmha_bwd_mma_dkdv_tma_kernel" if bwd else "fmha_bwd_mma_dkdv_kernel"
        for name, tier in ((f_name, fwd), (b_name, bwd)):
            assert any(k.startswith(f"{name}<{width}, 128, true, {tier}>") or
                       k.startswith(f"{name}<{width}, 128, true, {tier},") for k in kernels), (name, tier)
        assert any("fmha_bwd_mma_dq_kernel<" in k for k in kernels) == (bwd == 0)
        for i, (a, b) in enumerate(zip(first, second)):
            assert torch.isfinite(b).all()
            if i != 2 or bwd == 0:
                assert torch.equal(a, b), (width, i)
        print("HASH", width, *(hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                               for t in first), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_case(*map(int, sys.argv[1:]))
    else:
        clean = {k: v for k, v in os.environ.items() if not k.startswith("FLASH_MLA_SM120_")}
        for fwd, bwd in [(None, None), (0, 0), (0, None), (None, 0), (11, 9)]:
            env = clean.copy()
            for key, value in (("FWD", fwd), ("BWD", bwd)):
                if value is not None:
                    env[f"FLASH_MLA_SM120_{key}_MMA_CFG"] = str(value)
            print("CHECK", fwd, bwd, flush=True)
            process = subprocess.run([sys.executable, "-u", __file__,
                                      str(11 if fwd is None else fwd),
                                      str(9 if bwd is None else bwd)],
                                     env=env, stdout=subprocess.PIPE, text=True)
            print(process.stdout, flush=True)
            process.check_returncode()
            hashes = [s for s in process.stdout.splitlines() if s.startswith("HASH ")]
            assert len(hashes) == 2
            if fwd is None and bwd is None:
                default = hashes
            if (fwd, bwd) == (11, 9):
                # Exclude the dQ hash (field 4) from the atomic tier.
                for a, b in zip(hashes, default):
                    assert a.split()[:4] + a.split()[5:] == b.split()[:4] + b.split()[5:]
        print("PASS unset, explicit 0/0, 0/unset, unset/0, 11/9")
