#!/bin/bash
# Akita's standalone benchmark of a hiding opening against a clear one: two
# one-hot polynomials with 2^18 entries each, cut level 2, on one pinned core
# (the Whiteout rows of the LaZer table). Linux only (taskset, GNU time).
# Needs AKITA_DIR: a checkout of LayerZero-Labs/akita at branch whiteout/e2e.
#   WB_CORE  core to pin to (default 3)
# Logs: $WB_OUT/results/pcs/. Each run prints medians of 7 proofs and 10
# verifications; the paper reports the median of the three runs per mode.
set -uo pipefail
source "$(dirname "$0")/common.sh"
: "${AKITA_DIR:?set AKITA_DIR to a checkout of LayerZero-Labs/akita (branch whiteout/e2e)}"
R=$WB_OUT/results/pcs; mkdir -p "$R"; CORE=${WB_CORE:-3}
cd "$AKITA_DIR"; git rev-parse HEAD > "$R/akita.rev"
RUSTFLAGS="-C target-cpu=native" cargo test --locked --release -p akita-zk --test standalone_bench \
  --no-run --message-format=json > "$R/build.json" || { echo "BUILD FAILED"; exit 1; }
EXE=$(python3 -c "import json,sys; print([j['executable'] for j in map(json.loads,open(sys.argv[1])) if j.get('executable')][-1])" "$R/build.json")
bench() { # TAIL PROVE_REPS VERIFY_REPS [prefix command...]
  local tail=$1 p=$2 v=$3; shift 3
  RAYON_NUM_THREADS=1 AKITA_ZK_BENCH_PROVE_REPS=$p AKITA_ZK_BENCH_VERIFY_REPS=$v AKITA_ZK_BENCH_TAIL=$tail \
    "$@" taskset -c "$CORE" "$EXE" --ignored --nocapture --test-threads 1 bench_standalone_clear_vs_akita_zk
}
for r in 0 1 2; do
  for tail in direct offload; do
    echo "== $tail r$r $(date +%T) load=$(load)"
    bench $tail 7 10 > "$R/$tail-r$r.log" 2>&1; echo "   exit=$?"
  done
done
for tail in direct offload; do  # peak memory of one process that proves and verifies once
  echo "== memory $tail $(date +%T)"
  bench $tail 1 1 /usr/bin/time -v > "$R/mem-$tail.log" 2>&1; echo "   exit=$?"
done
echo "PCS DONE $(date +%T)"
