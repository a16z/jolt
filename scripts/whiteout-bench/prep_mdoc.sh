#!/bin/bash
# Collect each workload separately. The packaged catalogs lack its advice rows.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"
export JOLT_PATH="$BIN/jolt"
P=$WB_OUT/prep
S=$JOLT/crates/jolt-akita/schedules
mkdir -p "$P/smoke"
for w in mdoc mdoc_mldsa mdoc_mldsa_plain; do
  bundle=$P/bundle-$w
  shapes=$P/$w-shapes.json
  log=$P/collect-$w.log
  if ! JOLT_BENCH_WORKLOAD=$w JOLT_ZK_SCHEDULE_CUTS=2,3 JOLT_ZK_SCHEDULE_CASES="$shapes" \
    JOLT_AKITA_SCHEDULE_DIR="$S" "$BIN/zk" --exact schedule_cases::collect_mdoc_zk_schedule_cases \
    --ignored --nocapture > "$log" 2>&1 || ! grep -q 'test result: ok. 1 passed' "$log"; then
    echo "Collection failed. See $log" >&2
    exit 1
  fi
  mkdir -p "$bundle"
  cp "$S"/jolt-fp128-dense-*.aks "$S"/jolt-fp128-onehot-*.aks "$bundle/"
  "$BIN/gen_zk_schedules" direct "$shapes" "$bundle" > "$P/gen-$w.log" 2>&1 ||
    { echo "Generation failed. See $P/gen-$w.log" >&2; exit 1; }
  settings=(JOLT_BENCH_THREADS=16 JOLT_BENCH_WORKLOAD="$w" JOLT_BENCH_PROVE_ITERS=1
    JOLT_BENCH_VERIFY_ITERS=3 JOLT_AKITA_SCHEDULE_DIR="$bundle")
  benchmark "$P/smoke/$w-clear.log" clear "${settings[@]}"
  for cut in 3 2; do
    benchmark "$P/smoke/$w-k$cut.log" zk "${settings[@]}" JOLT_ZK_CUT="$cut"
  done
  echo "$w proved and verified in clear mode and at cuts 3 and 2"
done
