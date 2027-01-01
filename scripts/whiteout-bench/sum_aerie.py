"""Medians of the Aerie sweep from run_aerie.sh.

Usage: python3 sum_aerie.py RESULTS_DIR
For each number of signatures: proof bytes beyond the salts (KiB), bytes per
signature, proving time (s) and one-thread verification time (ms) for clear
and Whiteout, the Sigma-protocol attempts and peak memory (GiB) of the Whiteout
runs, and the differences.
"""
import glob, os, re, statistics as st, sys

def peak_rss_gib(text):
    m = re.search(r"(\d+)\s+maximum resident set size", text)  # macOS time -l, bytes
    if m:
        return int(m.group(1)) / 2**30
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text)  # GNU time -v
    return int(m.group(1)) / 2**20 if m else float("nan")

d = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    m = re.match(r"(clear|zk)-512-(\d+)-r(\d+)\.log", os.path.basename(f))
    if not m:
        continue
    t = open(f).read()
    if "test result: ok. 1 passed" not in t:
        sys.exit(f"{f}: missing a successful benchmark run")
    g = lambda k: float(re.search(k + r"=([\d.]+)", t).group(1))
    att = re.search(r"sigma_attempts: (\d+)", t)
    d.setdefault((m.group(1), int(m.group(2))), []).append(dict(
        prove=g("prove_ms"), verify=g("verify_1t_median_ms"),
        total=g("bytes_payload_total") if "bytes_payload_total=" in t else g("bytes_total"),
        salts=g("bytes_salts"), attempts=int(att.group(1)) if att else None, rss=peak_rss_gib(t)))

if not d:
    sys.exit(f"No Aerie logs in {sys.argv[1]}")

print("signatures | clear: n KiB B/sig prove_s verify_ms | zk: n KiB B/sig prove_s verify_ms attempts GiB"
      " | +KiB +s +% +ms")
for n in sorted({k[1] for k in d}):
    row, vals = f"{n:6d}", {}
    for mode in ("clear", "zk"):
        rs = d.get((mode, n), [])
        if not rs:
            row += f" | {mode}: -"
            continue
        kib = st.median((r["total"] - r["salts"]) / 1024 for r in rs)
        bps = st.median(r["total"] / n for r in rs)
        p = st.median(r["prove"] for r in rs) / 1000
        v = st.median(r["verify"] for r in rs)
        vals[mode] = (kib, p, v)
        row += f" | {mode}: {len(rs)} {kib:.1f} {bps:.2f} {p:.3f} {v:.1f}"
        if mode == "zk":
            row += f" {[r['attempts'] for r in rs]} {max(r['rss'] for r in rs):.2f}"
    if len(vals) == 2:
        (ck, cp, cv), (zk, zp, zv) = vals["clear"], vals["zk"]
        row += f" | +{zk - ck:.1f} +{zp - cp:.3f} +{100 * (zp - cp) / cp:.0f}% +{zv - cv:.1f}"
    print(row)
