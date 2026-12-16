"""Medians of the salt comparison from run_mdoc_salt.sh salt.

Usage: python3 sum_salt.py RESULTS_DIR
Prints, per workload and salt mode, the proof size, proving and one-thread
verification times, the Whiteout prefix and tail times, and the number of
Sigma-protocol attempts in each run.
"""
import glob, json, os, re, statistics as st, sys

data = {}
for f in glob.glob(os.path.join(sys.argv[1], "*.log")):
    m = re.match(r"(mdoc|fib80000)-(lhl|mlwe|none|clear)-r(\d+)\.log", os.path.basename(f))
    if not m:
        continue
    for line in open(f):
        if line.startswith("BENCH_JSON"):
            data.setdefault((m.group(1), m.group(2)), []).append(json.loads(line[len("BENCH_JSON "):]))

for (w, v), js in sorted(data.items()):
    pm = [j["prove"]["total"]["median_ms"] for j in js]
    vm = [j["verify"]["1"]["total"]["median_ms"] for j in js]
    pb = [j["proof_bytes"] for j in js]
    phase = lambda k: [j["prove"]["phases"].get(k, {}).get("median_ms") for j in js]
    prefix, tail = phase("akita_zk_masked_prefix"), phase("akita_zk_tail")
    attempts = [j["prove"]["nested"].get("akita_zk_tail/sigma/sigma_attempts", {}).get("median_count") for j in js]
    s = (f"{w:8} {v:5} n={len(js)} proof {st.median(pb):,.0f} B ({min(pb)}..{max(pb)}) "
         f"prove {st.median(pm) / 1000:.3f} s [{min(pm) / 1000:.3f}..{max(pm) / 1000:.3f}] "
         f"verify {st.median(vm):.2f} ms")
    if prefix[0] is not None:
        s += f" prefix {st.median(prefix) / 1000:.3f} s tail {st.median(tail) / 1000:.3f} s attempts {attempts}"
    print(s)
