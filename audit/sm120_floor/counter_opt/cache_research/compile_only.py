"""CPU-only CUDA compile with no visible device. Keep the workstation RAM reserves."""
import datetime, os, signal, subprocess, sys, time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
stage,=sys.argv[1:]
assert stage in ('qopt3','checked')
scope=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
assert int((scope/'memory.max').read_text())<=8*2**30 and int((scope/'memory.swap.max').read_text())==0
def sample():
    win=int(subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',
        'Add-Type -AssemblyName Microsoft.VisualBasic; $m=New-Object Microsoft.VisualBasic.Devices.ComputerInfo; [math]::Floor($m.AvailablePhysicalMemory/1MB)'],timeout=10))
    wsl=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1024
    print(datetime.datetime.now().isoformat(timespec="seconds"), win, wsl, int((scope/'memory.current').read_text())//2**20,
          int((scope/'memory.peak').read_text())//2**20, flush=True)
    assert win>=24576 and wsl>=16384
    return win
assert sample()>=40960
here=Path(__file__).resolve().parent
args=[str(here/'relink.py'),stage] if stage=='checked' else [str(here.parent/'build.py'),stage,'fwd','bwd:s2']
task=subprocess.Popen([sys.executable,'-u',*args],start_new_session=True)
try:
    while True:
        try:
            rc=task.wait(timeout=4)
            sample()
            sys.exit(rc)
        except subprocess.TimeoutExpired:
            sample()
finally:
    if task.poll() is None:
        os.killpg(task.pid,signal.SIGTERM)
        time.sleep(1)
        if task.poll() is None:
            os.killpg(task.pid,signal.SIGKILL)
