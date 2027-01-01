#!/bin/bash
# Akita's standalone benchmark of a hiding opening against a clear one: two
# one-hot polynomials with 2^18 entries each, cut level 2, on one pinned core
# (the Whiteout rows of the LaZer table). Linux only (taskset, GNU time).
# Needs AKITA_DIR: a checkout of LayerZero-Labs/akita at 5658dae25.
#   WB_CORE  core to pin to (default 3)
# Logs: $WB_OUT/results/pcs/. Each run prints medians of 7 proofs and 10
# verifications; the paper reports the median of the three runs per mode.
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${AKITA_DIR:?set AKITA_DIR to a checkout of LayerZero-Labs/akita (5658dae25)}"
R=$WB_OUT/results/pcs; mkdir -p "$R"; CORE=${WB_CORE:-3}
cd "$AKITA_DIR"
require_revision . 5658dae258a29b1d407a54559b15ae7ae068dc04
export CARGO_TARGET_DIR="$WB_OUT/pcs-target"
git rev-parse HEAD > "$R/akita.rev"
RUSTFLAGS="-C target-cpu=native" build_test pcs-bench standalone_bench -p akita-zk --test standalone_bench
bench() { # TAIL PROVE_REPS VERIFY_REPS [prefix command...]
  local tail=$1 p=$2 v=$3; shift 3
  RAYON_NUM_THREADS=1 AKITA_ZK_BENCH_PROVE_REPS=$p AKITA_ZK_BENCH_VERIFY_REPS=$v AKITA_ZK_BENCH_TAIL=$tail \
    "$@" taskset -c "$CORE" "$BIN/pcs-bench" --ignored --nocapture --test-threads 1 bench_standalone_clear_vs_akita_zk
}
for r in 0 1 2; do
  for tail in direct offload; do
    echo "== $tail r$r $(date +%T) load=$(load)"
    bench "$tail" 7 10 > "$R/$tail-r$r.log" 2>&1
    grep -q "test result: ok. 1 passed" "$R/$tail-r$r.log"
  done
done
for tail in direct offload; do  # peak memory of one process that proves and verifies once
  echo "== memory $tail $(date +%T)"
  bench "$tail" 1 1 /usr/bin/time -v > "$R/mem-$tail.log" 2>&1
  grep -q "test result: ok. 1 passed" "$R/mem-$tail.log"
done
echo "PCS DONE $(date +%T)"
