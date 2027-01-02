"""Compare original 18321a7 audit hashes and a fresh run of the same fixtures."""
import json
import os
from pathlib import Path
import sys

root = Path(sys.argv[1])
original = Path(os.environ["VAP"]) / "logs/fmla_bitid_18321a7"
def read(folder, label):
    run = json.loads((folder/(label+".json")).read_text())
    print(label,run["ident"]["library_sha256"],run["ident"]["env"])
    return run["cases"]

def mismatches(a, b, field="e0"):
    diff = {}
    for name in sorted(a.keys() & b.keys()):
        x,y = a[name][field],b[name][field]
        assert "error" not in x and "error" not in y, (name,x,y)
        keys = sorted(k for k in (x.keys() | y.keys()) if x.get(k) != y.get(k))
        if keys:
            diff[name] = keys
    return diff

def repeat(run,field):
    diff = {}
    for name,case in run.items():
        x,y=case["e0"],case[field]
        assert not any(case["nonfinite"].values()) and "error" not in x and "error" not in y
        assert x.keys()==y.keys()
        keys=sorted(k for k in x if x[k]!=y[k])
        if keys:
            diff[name]=keys
    print(field,"differs from first eager",len(diff),diff)
    return diff

a=read(original,"default__A")
b=read(original,"legacy__B")
c=read(original,"vapor__B")
build=sys.argv[2]
z=read(root,build+"_legacy_fixture")
v=read(root,build+"_unset_fixture")
assert not json.loads((root/(build+"_unset_fixture.json")).read_text())["ident"]["env"]
assert json.loads((root/(build+"_legacy_fixture.json")).read_text())["ident"]["env"] == {
    "FLASH_MLA_SM120_FWD_MMA_CFG":"0", "FLASH_MLA_SM120_BWD_MMA_CFG":"0"}
assert len(z)==len(v)==44
assert set(z)==set(v)==set(c)
assert set(b) <= set(z) and len(b)==43
for field in ["e0","e1","g"]:
    d=mismatches(z,b,field)
    print(field,"0/0 vs 0/0 on 18321a7",len(b)-len(d),"/",len(b),"equal",d)
    assert not d
    d=mismatches(v,c,field)
    print(field,"unset vs explicit 11/9 on 18321a7",len(c)-len(d),"/",len(c),"equal",d)
    assert all(keys==["grad0"] for keys in d.values())
for name,run in (("0/0",z),("11/9",v)):
    print(name,len(run),"cases")
    for field in ["e1","g"]:
        d=repeat(run,field)
        assert not d or (name=="11/9" and all(keys==["grad0"] for keys in d.values()))
d=mismatches(z,a)
print("0/0 vs installed unset",len(a)-len(d),"/",len(a),"equal",d,"skipped",sorted(z.keys()-a.keys()))
assert all(name.startswith("l_") or name=="x_fixedlen_b2" for name in d)
print("PASS")
