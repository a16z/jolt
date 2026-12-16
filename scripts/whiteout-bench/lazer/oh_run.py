# oh_run.py <bench> <size> <zk 0|1> <reps>: run one Toolkit benchmark case; prints the C timing tree and wall times.
import sys, random, re
bench, size, zk, reps = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4])
files = {"expansion": "benchmark_expansion.py", "compression": "benchmark_compression.py",
         "membership": "benchmark_membership_proof.py", "blind": "benchmark_blind_sign.py"}
src = open(files[bench]).read().split("\n")
head = []
for line in src:
    if re.match(r"^for ", line): break
    head.append(line)
g = {"__name__": "oh_bench"}
exec("\n".join(head), g)
import os
if os.environ.get("OH_DEBUG"):
    _ps = g["proof_statement"]
    g["proof_statement"] = lambda *a, **k: _ps(*a, **{**k, "debug": True})
call = {"expansion": lambda: g["benchmark_expansion"](size, zk, True),
        "compression": lambda: g["benchmark_compression"](size, zk),
        "membership": lambda: g["benchmark_membership_proof"](64, size, zk),
        "blind": lambda: g["benchmark_blind_signatures"](size, zk)}[bench]
random.seed(0)
for r in range(reps):
    print(f"=== OH rep={r} bench={bench} size={size} zk={int(zk)}", flush=True)
    out = call()
    print(f"=== OH result rep={r} " + " ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in out), flush=True)
