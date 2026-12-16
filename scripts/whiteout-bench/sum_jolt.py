"""Medians of the BENCH_JSON lines from run_jolt.sh or run_mdoc_salt.sh mdoc.

Usage: python3 sum_jolt.py RESULTS_DIR [OUT.json]
Prints one line per (threads, workload, variant): median proving time and its
spread across runs, median one-thread verification time, proof size and peak
memory.
"""
import glob, json, math, os, re, statistics as st, sys

data = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    m = re.match(r"t(\d+)-(.+)-(clear|k3off|k3|k2)-r(\d+)\.log", os.path.basename(f))
    if not m:
        continue
    key = (int(m.group(1)), m.group(2), m.group(3))
    for line in open(f):
        if line.startswith("BENCH_JSON"):
            data.setdefault(key, []).append(json.loads(line[len("BENCH_JSON "):]))

out = {}
for (th, w, v), js in sorted(data.items(), key=lambda kv: (kv[0][0], kv[1][0]["trace_length"], kv[0][2])):
    pm = [j["prove"]["total"]["median_ms"] for j in js]
    vm = [j["verify"]["1"]["total"]["median_ms"] for j in js]
    pb = [j["proof_bytes"] for j in js]
    rss = [j["peak_rss_bytes"] for j in js]
    rec = dict(n=len(js), log_T=int(math.log2(js[0]["trace_length"])), prove_s=st.median(pm) / 1000,
               prove_spread_s=(max(pm) - min(pm)) / 1000, verify_ms=st.median(vm),
               proof_kib=st.median(pb) / 1024, proof_bytes_range=(min(pb), max(pb)), rss_gib=max(rss) / 2**30)
    out[f"{th}/{w}/{v}"] = rec
    print(f"t={th:2} {w:10} T=2^{rec['log_T']} {v:5} n={rec['n']} prove {rec['prove_s']:.3f} s "
          f"(spread {rec['prove_spread_s']:.3f}) verify {rec['verify_ms']:.2f} ms "
          f"proof {rec['proof_kib']:.1f} KiB {rec['proof_bytes_range']} memory {rec['rss_gib']:.2f} GiB")
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
