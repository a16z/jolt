#!/usr/bin/env python3
"""Generate a summary table of benchmark results from CSV data."""

import argparse
import csv
import sys

BENCHMARKS = ['fibonacci', 'sha2-chain', 'sha3-chain', 'btreemap']
BENCHMARK_LABELS = ['Fibonacci', 'SHA2-chain', 'SHA3-chain', 'BTreeMap']

# `benchmark_name` suffix of each protocol's CSV rows (`PROTOCOL_SUFFIX` in
# crates/jolt-prover/src/profile.rs).
PROTOCOL_ROW_SUFFIXES = {
    'dory': '',
    'dory-bls12-381': '_bls12_381',
    'akita': '_akita',
}

METRICS = {
    'proving_hz': {'label': 'Prover Speed (kHz)', 'format': '{:.1f}', 'suffix': ' kHz'},
    'prover_time_s': {'label': 'Prover Time', 'format': '{:.2f}', 'suffix': 's'},
    'setup_time_s': {'label': 'PCS Setup Time', 'format': '{:.3f}', 'suffix': 's'},
    'verifier_parallel_time_s': {
        'label': 'Parallel Verifier Time', 'format': '{:.3f}', 'suffix': 's'},
    'verifier_single_thread_time_s': {
        'label': 'Single-thread Verifier Time', 'format': '{:.3f}', 'suffix': 's'},
    'trace_length': {'label': 'Trace Length', 'format': '{:.0f}', 'suffix': ''},
    'proof_size': {'label': 'Proof Size', 'format': '{:.1f}', 'suffix': ' KB'},
    'proof_size_compressed': {'label': 'Compressed Proof', 'format': '{:.1f}', 'suffix': ' KB'},
}


def format_value(value, metric):
    """Format a value according to the metric type."""
    config = METRICS[metric]
    if metric in ['proof_size', 'proof_size_compressed']:
        value = value / 1024  # Convert bytes to KB
    elif metric == 'proving_hz':
        value = value / 1000  # Convert Hz to kHz
    formatted = config['format'].format(value)
    return formatted + config['suffix']


def main():
    parser = argparse.ArgumentParser(
        description='Generate summary table from benchmark CSV')
    parser.add_argument('--csv',
                        default='benchmark-runs/modular_timings.csv',
                        help='Path to the benchmark CSV file '
                             '(written by `jolt-prover benchmark`)')
    parser.add_argument('--metric', default='proving_hz',
                        choices=list(METRICS.keys()),
                        help='Metric to display in the table')
    parser.add_argument('--protocol', choices=list(PROTOCOL_ROW_SUFFIXES),
                        default='dory',
                        help='Protocol rows to display (default: dory)')
    parser.add_argument('--backend', default='reference',
                        help='Kernel backend rows to display, as named in the '
                             'CSV backend column (default: reference)')
    parser.add_argument('--akita-chunk-profile',
                        metavar='w<chunks>r<levels>', default='w1r0',
                        help='Akita chunk geometry to display (default: w1r0)')
    args = parser.parse_args()
    if args.protocol != 'akita' and args.akita_chunk_profile != 'w1r0':
        parser.error('--akita-chunk-profile requires --protocol akita')
    profile_label = (f", {args.akita_chunk_profile}"
                     if args.protocol == 'akita' else '')

    print(f"\nBenchmark Summary ({args.protocol}{profile_label}, {args.backend}, "
          f"{METRICS[args.metric]['label']})")
    print("=" * 60)

    # Print header
    header = " Scale | " + \
        " | ".join(f"{label:>12}" for label in BENCHMARK_LABELS)
    print(header)
    separator = "-------| " + " | ".join("-" * 12 for _ in BENCHMARKS)
    print(separator)

    # Read data
    data = {}
    backends = set()
    try:
        with open(args.csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                backend = row.get('backend') or 'reference'
                backends.add(backend)
                if backend != args.backend:
                    continue
                if not row[args.metric]:
                    continue
                scale = int(row['scale'])
                bench_type = row['benchmark_name']
                value = float(row[args.metric])
                if scale not in data:
                    data[scale] = {}
                data[scale][bench_type] = value
    except FileNotFoundError:
        print(f"Error: CSV file not found at {args.csv}")
        sys.exit(1)
    except KeyError as e:
        print(f"Error: Column {e} not found in CSV")
        sys.exit(1)

    if backends and args.backend not in backends:
        sys.exit(f"Error: no rows for backend '{args.backend}' in {args.csv} "
                 f"(backends found: {', '.join(sorted(backends))})")

    # Print table
    for scale in sorted(data.keys()):
        row_data = data[scale]
        values = []
        for bench in BENCHMARKS:
            row_name = bench + PROTOCOL_ROW_SUFFIXES[args.protocol]
            if args.protocol == 'akita' and args.akita_chunk_profile != 'w1r0':
                row_name += f'_{args.akita_chunk_profile}'
            if row_name in row_data:
                formatted = format_value(row_data[row_name], args.metric)
                values.append(f"{formatted:>12}")
            else:
                values.append(f"{'':12}")
        scale_str = f"2^{scale}"
        print(f"{scale_str:>6} | " + " | ".join(values))


if __name__ == '__main__':
    main()
