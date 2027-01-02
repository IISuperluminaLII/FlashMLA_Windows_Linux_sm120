"""Run one WSL benchmark group with a hard cgroup cap and a Windows RAM reserve."""
import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

MIB = 1 << 20
scope = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
cap = (scope / "memory.max").read_text().strip()
if cap == "max" or int(cap) > 16 * 1024 * MIB:
    raise SystemExit("Run within systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0")
device = "GPU-8458a740-0aea-740f-c13c-18b24003ad3b"
if os.environ.get("CUDA_VISIBLE_DEVICES") != device:
    raise SystemExit("Expected the workstation RTX PRO 6000 UUID")
name, used = subprocess.check_output(["nvidia-smi", "-i", device, "--query-gpu=name,memory.used",
                                      "--format=csv,noheader,nounits"], text=True).strip().split(",")
if "RTX PRO 6000 Blackwell" not in name or int(used) > 200:
    raise SystemExit("Unexpected or busy device")
print("Time WindowsFreeMiB WSLAvailableMiB ScopeMiB ScopePeakMiB", flush=True)


def sample():
    win = int(subprocess.check_output([
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        "$m=New-Object Microsoft.VisualBasic.Devices.ComputerInfo; "
        "[math]::Floor($m.AvailablePhysicalMemory/1MB)"], timeout=10))
    avail = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024
    print(datetime.datetime.now().isoformat(timespec="seconds"), win, avail,
          int((scope/"memory.current").read_text())//MIB, int((scope/"memory.peak").read_text())//MIB, flush=True)
    if win < 24576 or avail < 16384:
        raise SystemExit("Memory reserve reached")
    return win


if sample() < 40960:
    raise SystemExit("Less than 40 GiB of Windows RAM free at start")
process = subprocess.Popen(sys.argv[1:], start_new_session=True)
try:
    while True:
        try:
            code = process.wait(timeout=4)
            sample()
            raise SystemExit(code)
        except subprocess.TimeoutExpired:
            sample()
finally:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        time.sleep(1)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
