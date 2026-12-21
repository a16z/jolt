"""Summarize verified runs from run_jolt.sh or run_mdoc.sh."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_run(path, threads, workload, variant):
    with path.open() as log:
        rows = [json.loads(line[len("BENCH_JSON "):]) for line in log
                if line.startswith("BENCH_JSON ")]
    if len(rows) != 1:
        raise SystemExit(f"{path}: expected one benchmark result, found {len(rows)}")
    row = rows[0]
    expected = None if variant == "clear" else {
        "cut": int(variant[1]), "offload": variant == "k3off"
    }
    if (row["threads"] != threads or row["workload"] != workload
            or row["mode"] != ("clear" if expected is None else "zk")
            or row["variant"] != expected):
        raise SystemExit(f"{path}: benchmark configuration disagrees with filename")
    if row["prove"]["iterations"] < 1 or row["verify"]["1"]["iterations"] < 1:
        raise SystemExit(f"{path}: missing proving or verification samples")
    return row


def execution(row):
    return row["cycles"], row["trace_length"], row["chunk_bits"]


def summarize(rows):
    if len({execution(row) for row in rows}) != 1:
        raise SystemExit("Cannot combine runs with different cycles, trace lengths or chunk widths")
    prove = [row["prove"]["total"]["median_ms"] for row in rows]
    verify = [row["verify"]["1"]["total"]["median_ms"] for row in rows]
    sizes = [row["proof_bytes"] for row in rows]
    return {
        "n": len(rows),
        "log_T": rows[0]["trace_length"].bit_length() - 1,
        "prove_s": median(prove) / 1000,
        "prove_spread_s": (max(prove) - min(prove)) / 1000,
        "verify_ms": median(verify),
        "proof_kib": median(sizes) / 1024,
        "proof_bytes_range": (min(sizes), max(sizes)),
        "rss_gib": max(row["peak_rss_bytes"] for row in rows) / 2**30,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    data = defaultdict(list)
    executions = {}
    for path in sorted(args.results.glob("*.log")):
        match = re.fullmatch(r"t(\d+)-(.+)-(clear|k3off|k3|k2)-r\d+\.log", path.name)
        if match:
            key = (int(match[1]), match[2], match[3])
            row = read_run(path, *key)
            shape = execution(row)
            expected = executions.setdefault(key[:2], shape)
            if shape != expected:
                raise SystemExit(f"{path}: (cycles, trace_length, chunk_bits) {shape} "
                                 f"differs from {expected}")
            data[key].append(row)
    if not data:
        parser.error(f"no matching benchmark logs in {args.results}")
    output = {}
    for (threads, workload, variant), rows in sorted(data.items()):
        rec = summarize(rows)
        output[f"{threads}/{workload}/{variant}"] = rec
        print(f"t={threads:2} {workload:10} T=2^{rec['log_T']} {variant:5} n={rec['n']} "
              f"prove {rec['prove_s']:.3f} s (spread {rec['prove_spread_s']:.3f}) "
              f"verify {rec['verify_ms']:.2f} ms proof {rec['proof_kib']:.1f} KiB "
              f"{rec['proof_bytes_range']} memory {rec['rss_gib']:.2f} GiB")
    if args.output:
        args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
