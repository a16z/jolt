#!/bin/bash
# Build the Whiteout schedule bundles for the mDOC guests and for the salt
# comparison, then prove each configuration once. The packaged bundle has no
# row for the mDOC opening shapes, and each salt mode changes the shapes.
# The mDOC guests are the ECDSA guest (workload mdoc) and the ML-DSA-44 guest
# with inlines (mdoc_mldsa) and without (mdoc_mldsa_plain).
# Run after build.sh jolt salt; rerun after every rebuild.
# Usage: prep_mdoc_salt.sh            Output: $WB_OUT/prep
set -uo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"  # guest builds need the Jolt workspace root
P=$WB_OUT/prep; S=$JOLT/crates/jolt-akita/schedules
rm -rf "$P"; mkdir -p "$P/smoke"
echo "START prep $(date +%T) jolt=$(git rev-parse --short HEAD) jolt-cli=$(command -v jolt)"
fail() { echo "FAILED prep: $* $(date +%T)"; exit 1; }
okrun() { grep -q "test result: ok" "$1" || fail "$(basename "$1")"; }
copy_clear() { rm -rf "$1"; mkdir -p "$1"; cp "$S"/jolt-fp128-dense-*.aks "$S"/jolt-fp128-onehot-*.aks "$1"/; }

# mDOC: for each guest, shapes at cut levels 2 and 3, then a bundle with the
# clear catalogs.
MDOC=(mdoc mdoc_mldsa mdoc_mldsa_plain)
for w in "${MDOC[@]}"; do
  JOLT_BENCH_WORKLOAD=$w JOLT_ZK_SCHEDULE_CUTS=2,3 JOLT_ZK_SCHEDULE_CASES=$P/$w-shapes.json "$BIN/zk" \
    --exact schedule_cases::collect_mdoc_zk_schedule_cases --ignored --nocapture > "$P/collect-$w.log" 2>&1
  okrun "$P/collect-$w.log"
  copy_clear "$P/bundle-$w"
  "$BIN/gen_zk_schedules" "$P/$w-shapes.json" "$P/bundle-$w" > "$P/gen-$w.log" 2>&1 || fail "gen-$w"
  echo "$w bundle $(date +%T)"
done

# Salt comparison: mDOC and Fibonacci at 2^20, cut level 3, one bundle per mode.
JOLT_AKITA_SCHEDULE_DIR=$S JOLT_ZK_SCHEDULE_CUTS=3 JOLT_ZK_SCHEDULE_MAX_LOG_T=20 \
  JOLT_ZK_SCHEDULE_CASES=$P/fib-shapes.json "$BIN/salt-zk" \
  --exact schedule_cases::collect_zk_schedule_cases --ignored --nocapture > "$P/collect-fib.log" 2>&1
okrun "$P/collect-fib.log"
python3 -c "import json,sys; json.dump(json.load(open(sys.argv[1])) + json.load(open(sys.argv[2])), open(sys.argv[3], 'w'))" \
  "$P/mdoc-shapes.json" "$P/fib-shapes.json" "$P/salt-shapes.json"
for m in lhl mlwe none; do
  copy_clear "$P/bundle-salt-$m"
  AKITA_ZK_SALT=$m "$BIN/salt-gen" "$P/salt-shapes.json" "$P/bundle-salt-$m" > "$P/gen-salt-$m.log" 2>&1 \
    || fail "gen-salt-$m"
  echo "salt bundle $m $(date +%T)"
done

smoke() { # NAME BINARY WORKLOAD ENV...
  local name=$1 bin=$2 w=$3 rc j; shift 3
  env "$@" JOLT_BENCH_THREADS=16 JOLT_BENCH_WORKLOAD=$w JOLT_BENCH_PROVE_ITERS=1 JOLT_BENCH_VERIFY_ITERS=3 \
    "$BIN/$bin" --exact benchmark::clear_vs_akita_zk --ignored --nocapture > "$P/smoke/$name.log" 2>&1
  rc=$?; j=$(grep -c BENCH_JSON "$P/smoke/$name.log")
  echo "smoke $name exit=$rc bench_json=$j $(date +%T)"
  [ "$rc" -eq 0 ] && [ "$j" -gt 0 ] || fail "smoke $name"
}
for w in "${MDOC[@]}"; do
  smoke "$w-clear" clear "$w" JOLT_AKITA_SCHEDULE_DIR="$P/bundle-$w"
  smoke "$w-k3" zk "$w" JOLT_AKITA_SCHEDULE_DIR="$P/bundle-$w" JOLT_ZK_CUT=3
  smoke "$w-k2" zk "$w" JOLT_AKITA_SCHEDULE_DIR="$P/bundle-$w" JOLT_ZK_CUT=2
done
for m in lhl mlwe none; do
  for w in fib80000 mdoc; do
    smoke "salt-$m-$w" salt-zk "$w" AKITA_ZK_SALT=$m AKITA_ZK_SALT_LOG=1 \
      JOLT_AKITA_SCHEDULE_DIR="$P/bundle-salt-$m" JOLT_ZK_CUT=3
  done
done
echo "DONE prep OK $(date +%T)"
