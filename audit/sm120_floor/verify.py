"""Verify the recorded suites and recompute paired statistics from replay.sh results."""
import ast
import json
from pathlib import Path
import re
from statistics import median
import sys

root = Path(sys.argv[1])


def lines(name):
    return (root / (name + ".txt")).read_text().splitlines()


def records(name):
    for line in lines(name):
        if line.startswith("DATA "):
            yield line[5:line.index("{")].strip(), json.loads(line[line.index("{"):])


def compare(label, a, b, count):
    assert len(a) == len(b) == count and min(a) > 0 and min(b) > 0
    wins = sum(x > y for x, y in zip(a, b))
    saved = 100 * (1 - median(b) / median(a))
    print(f"{label} {median(a):.5f} -> {median(b):.5f} ms, {saved:.2f}% saved, {wins}/{count} wins")
    return wins


for name in ("automatic", "repeat"):
    rows = list(records(name))
    assert len(rows) == 10
    wins = sum(compare(name + " " + shape, j["old_fb"], j["new_fb"], 21) for shape, j in rows)
    print(name, wins, "/210 forward + backward")
for name, expected, count in (("rotating", 2, 25), ("layer", 1, 21), ("wide", 12, 11)):
    rows = list(records(name))
    assert len(rows) == expected and lines(name)[-1] == "DONE"
    for shape, data in rows:
        a, b = (data["base_fb"], data["new_fb"]) if name == "wide" else (data["old"], data["auto"])
        compare(name + " " + shape, a, b, count)
assert "Installed control True" in lines("wide")

model = [line for line in lines("model") if re.match(r"^[0-9]+ \{", line)]
assert len(model) == 16 and lines("model")[-1] == "DONE"
assert sum(line.startswith("MLA_GRAD ") for line in lines("model")) == 32
assert sum(line.startswith("MLA_AGGREGATE") for line in lines("model")) == 2
vals = [ast.literal_eval(line[line.index("{"):line.index(" losses")]) for line in model][3:]
losses = [ast.literal_eval(re.search(r"losses (\[[^\]]*\])", line)[1]) for line in model]
assert all(max(row) - min(row) < 1.e-4 for row in losses)
print("Identical loss triples", sum(len(set(v)) == 1 for v in losses), "/", len(losses))
print("Median paired saving (ms)", median(v["old"] - v["auto"] for v in vals))
print("Median absolute difference between installed runs (ms)", median(abs(v["old"] - v["repeat"]) for v in vals))

expected = {
    "author": "RESULT 18 0", "author_gqa": "RESULT 16 0", "ref8k": "DONE",
    "suite": "RESULT 133 passed 0 failed", "fixed": "RESULT 6 / 6", "grouped": "RESULT 36 0",
    "isolated": "RESULT 48 0", "green_views": "RESULT 6 passed 0 failed", "cross": "DONE",
}
for name, status in expected.items():
    assert lines(name)[-1] == status, name
assert sum(line.startswith("PASS") for line in lines("ref8k")) == 8
for name in (
    "test_accuracy_vs_sdpa", "test_adversarial_accuracy", "test_bwd_cfg9_tma_tail",
    "test_bwd_cfg4_dkdv_identity", "_diag_sparse_decode", "_diag_sparse_decode_ext",
    "_diag_sparse_red", "_diag_sparse_bwd_redgreen", "_diag_dense_decode_perf", "fp8_5", "fp8_6",
):
    assert ", 0 failed" in lines(name)[-1], name
for tool in ("initcheck", "racecheck", "synccheck", "memcheck"):
    assert sum(line.startswith("PASS") for line in lines(tool)) == 6, tool
    assert "0 errors" in lines(tool)[-1], tool
    if tool == "racecheck":
        assert "0 hazards" in lines(tool)[-1] and "0 warnings" in lines(tool)[-1]
print("Checks passed")
