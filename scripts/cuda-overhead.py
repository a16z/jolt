#!/usr/bin/env python3
"""Compare CUDA driver time with device activity for one Jolt registers profile."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path


def report(db, summary):
    if summary["run"]["backend"] != "cuda" or len(summary.get("devices") or []) != 1:
        raise ValueError("expected a profile with one CUDA worker")
    upload = summary["spans"]["ResidentTrace::upload"]
    transfers = summary["transfers"]
    if upload["count"] != 1 or not transfers["trace_bytes"]:
        raise ValueError("expected one GPU and one nonempty trace upload")

    # The profiler timestamps its summary at flush, with whole-second precision.
    session = db.execute("""
        SELECT utcEpochNs, duration FROM TARGET_INFO_SESSION_START_TIME CROSS JOIN ANALYSIS_DETAILS
    """).fetchone()
    if not session or None in session:
        raise ValueError("missing Nsight capture interval")
    start, duration = session
    timestamp = summary["run"]["timestamp_unix_secs"]
    if not start // 10**9 <= timestamp <= (start + duration) // 10**9:
        raise ValueError("summary timestamp falls outside the Nsight capture")

    calls = defaultdict(list)
    for call in db.execute("""
        SELECT s.value AS name, r.start, r.end
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
        ORDER BY r.start
    """):
        calls[call["name"].partition("_v")[0]].append(call)

    kernels = db.execute("""
        SELECT s.value AS name, k.streamId, k.start, k.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
        ORDER BY k.start
    """).fetchall()
    names = [k["name"].partition("__")[0] for k in kernels]
    if names != ["registers_q", "registers_q_reduce", "registers_fold"]:
        raise ValueError(
            "expected one registers Q, reduction and fold on a single worker"
        )
    compute = kernels[0]["streamId"]
    if any(k["streamId"] != compute for k in kernels):
        raise ValueError("expected a single compute stream")

    # Trace chunks run on the transfer stream. Both scans upload weights
    # and read back results on the compute stream.
    copies = db.execute("""
        SELECT m.start, m.end, m.bytes, m.streamId, k.name AS direction
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER k ON k.id = m.copyKind
        ORDER BY m.start
    """).fetchall()
    uploads = [r for r in copies if r["direction"] == "CUDA_MEMCPY_KIND_HTOD"]
    downloads = [r for r in copies if r["direction"] == "CUDA_MEMCPY_KIND_DTOH"]
    for rows, key in ((uploads, "host_to_device"), (downloads, "device_to_host")):
        if sum(r["bytes"] for r in rows) != transfers[key]["bytes"]:
            raise ValueError(f"{key} bytes disagree with the profiler summary")
    trace = [r for r in uploads if r["streamId"] != compute]
    weights = [r for r in uploads if r["streamId"] == compute]
    if (
        len(weights) != 2
        or len(downloads) != 2
        or any(r["streamId"] != compute for r in downloads)
    ):
        raise ValueError("expected weights and readback for each of the two scans")
    if (
        sum(r["bytes"] for r in trace) != transfers["trace_bytes"]
        or len({r["streamId"] for r in trace}) != 1
    ):
        raise ValueError("trace stream bytes disagree with the profiler summary")

    pools = calls["cuMemAllocFromPoolAsync"]
    first_copy = trace[0]["start"]
    trace_alloc = [r for r in pools if r["start"] < first_copy]
    scratch = [r for r in pools if r["start"] >= first_copy]
    if (
        len(trace_alloc) != 1
        or not calls["cuMemHostAlloc"]
        or not calls["cuMemFreeHost"]
        or len(calls["cuMemcpyDtoHAsync"]) != len(downloads)
        or len(calls["cuLaunchKernel"]) != len(kernels)
    ):
        raise ValueError(
            "expected staged upload, capture with --cuda-trace-all-apis=true"
        )

    def elapsed(rows):
        return sum(r["end"] - r["start"] for r in rows)

    wall = upload["total_ns"]
    busy = elapsed(trace)
    window = trace[-1]["end"] - first_copy
    if not 0 < busy <= window <= wall:
        raise ValueError("invalid trace copy durations")

    def show(label, rows):
        print(f"{label:<32} {len(rows):5} {elapsed(rows) / 1e6:12.4f}")

    print("Host driver calls                Count           ms")
    show("Trace allocation", trace_alloc)
    show("Scratch allocations", scratch)
    for name in (
        "cuMemHostAlloc",
        "cuMemFreeHost",
        "cuMemGetInfo",
        "cuEventSynchronize",
        "cuMemcpyHtoDAsync",
        "cuLaunchKernel",
        "cuMemcpyDtoHAsync",
        "cuStreamSynchronize",
    ):
        show(name, calls[name])

    print("\nGPU activity                     Count           ms")
    show("Trace H2D", trace)
    show("Weights H2D", weights)
    for kernel in kernels:
        show(kernel["name"], [kernel])
    show("Readback D2H", downloads)

    # Pageable readback can block inside the enqueue call itself. Kernels
    # are serial on this stream, so each intersection counts once.
    overlap = sum(
        max(0, min(k["end"], r["end"]) - max(k["start"], r["start"]))
        for k in kernels
        for r in calls["cuMemcpyDtoHAsync"]
    )
    print(f"\nReadback API overlap with kernels {overlap / 1e6:16.4f} ms")
    print(f"Trace upload wall time            {wall / 1e6:16.4f} ms")
    print(f"Time outside the trace copy window{(wall - window) / 1e6:16.4f} ms")
    print(f"Gaps between trace copies         {(window - busy) / 1e6:16.4f} ms")
    print(
        f"Trace H2D while active            {transfers['trace_bytes'] / busy:16.2f} GB/s"
    )
    print(
        f"Trace H2D including staging       {transfers['trace_bytes'] / wall:16.2f} GB/s"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Nsight Systems SQLite export")
    parser.add_argument(
        "summary", type=Path, help="Jolt summary.json from the same proof"
    )
    args = parser.parse_args()
    try:
        with closing(
            sqlite3.connect(args.capture.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.row_factory = sqlite3.Row
            report(db, json.loads(args.summary.read_text()))
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
