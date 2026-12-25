#!/bin/bash
# Shared by the benchmark scripts. Resolve paths before changing directories.
WB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
JOLT=$(cd "$WB_DIR/../.." && pwd)
WB_OUT=${WB_OUT:-$JOLT/target/whiteout-bench}
mkdir -p "$WB_OUT"
WB_OUT=$(cd "$WB_OUT" && pwd)
BIN=$WB_OUT/bin
mkdir -p "$BIN" "$WB_OUT/tmp"
export TMPDIR="$WB_OUT/tmp" PATH="$BIN:$PATH" PAGER=cat LC_ALL=C

require_revision() {
  local head expected
  head=$(git -C "$1" rev-parse HEAD)
  expected=$(git -C "$1" rev-parse --verify "$2^{commit}")
  local changes
  changes=$(git -C "$1" status --porcelain)
  if [[ "$head" != "$expected" || -n "$changes" ]]; then
    echo "Expected a clean checkout of $2 in $1" >&2
    exit 1
  fi
}

# Cargo also emits executables for dependencies and build scripts.
build_test() {
  local name=$1 target=$2 exe
  shift 2
  exe=$(cargo build --locked --release --message-format=json "$@" |
    python3 -c 'import json, sys
[path] = [row["executable"] for row in map(json.loads, sys.stdin)
          if row.get("executable") and row["profile"]["test"]
          and row["target"]["name"] == sys.argv[1]]
print(path)' "$target")
  cp "$exe" "$BIN/$name"
}

# The sweep selects each variant explicitly.
unset JOLT_ZK_OFFLOAD_TAIL JOLT_BENCH_K256 JOLT_ZK_BENCH_K256 JOLT_BENCH_CLEAR_LOG
unset JOLT_PATH JOLT_AKITA_ZK_BENCH_CHILD JOLT_ZK_CUT JOLT_AKITA_SCHEDULE_DIR
unset JOLT_BENCH_MEMORY_PHASES AKITA_ZK_SALT AKITA_ZK_SALT_LOG

# A filtered test binary also exits successfully when it runs zero tests.
benchmark() {
  local log=$1 binary=$2
  shift 2
  if ! env JOLT_PATH="$BIN/jolt" "$@" "$BIN/$binary" --exact benchmark::clear_vs_akita_zk --ignored --nocapture > "$log" 2>&1 ||
     ! grep -q '^BENCH_JSON ' "$log"; then
    echo "Benchmark failed. See $log" >&2
    exit 1
  fi
}

load() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg
  else sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'; fi
}
quiet() {
  local t=0
  while [ "$t" -lt "$1" ]; do
    awk -v l="$(load)" -v m="$2" 'BEGIN{exit !(l<m)}' && return 0
    sleep 20; t=$((t + 20))
  done
}
