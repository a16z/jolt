#!/bin/bash
# Timed mDOC and salt-comparison runs with the bundles from prep_mdoc_salt.sh.
# Usage: run_mdoc_salt.sh mdoc|mldsa|salt
#   mdoc   the ECDSA mDOC guest: clear, cut level 3 and cut level 2, at 1 and
#          16 threads, 5 rounds each (the mDOC table of the paper)
#   mldsa  the same for the ML-DSA-44 mDOC guest, with inlines (workload
#          mdoc_mldsa) and without (mdoc_mldsa_plain)
#   salt   leftover-hash-lemma, MLWE and no salt at cut level 3, plus clear, on
#          the ECDSA mDOC guest and Fibonacci at 2^20, one thread, 5 rounds
#          (the salt table of the paper)
# Logs: $WB_OUT/results/<mdoc|mldsa|salt>/. Summarize with sum_jolt.py (mdoc,
# mldsa) or sum_salt.py (salt).
set -uo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"  # guest builds need the Jolt workspace root
P=$WB_OUT/prep; R=$WB_OUT/results/$1; mkdir -p "$R"
one() { # LOG BINARY ENV...
  local log=$1 bin=$2 before rc; shift 2
  before=$(load)
  env "$@" JOLT_BENCH_PROVE_ITERS=3 JOLT_BENCH_VERIFY_ITERS=11 \
    "$BIN/$bin" --exact benchmark::clear_vs_akita_zk --ignored --nocapture > "$R/$log" 2>&1
  rc=$?
  grep -q "test result: ok" "$R/$log" || rc=${rc/#0/99}
  echo "$(date +%T) $log exit=$rc load_before=$before load_after=$(load)"
  [ "$rc" = 0 ] || { echo "ABORT: $log failed"; exit 1; }
}
echo "START $1 $(date)"
case $1 in
  mdoc|mldsa) V=(clear k3 k2)
    if [ "$1" = mdoc ]; then W=(mdoc); else W=(mdoc_mldsa mdoc_mldsa_plain); fi
    for w in "${W[@]}"; do for th in 1 16; do for round in 0 1 2 3 4; do for i in 0 1 2; do
      v=${V[$(( (i + round) % 3 ))]}
      envs=(JOLT_AKITA_SCHEDULE_DIR=$P/bundle-$w JOLT_BENCH_THREADS=$th JOLT_BENCH_WORKLOAD=$w)
      case $v in clear) bin=clear ;; k3) bin=zk; envs+=(JOLT_ZK_CUT=3) ;; k2) bin=zk; envs+=(JOLT_ZK_CUT=2) ;; esac
      one "t$th-$w-$v-r$round.log" "$bin" "${envs[@]}"
    done; done; done; done ;;
  salt) V=(lhl mlwe none clear)
    for round in 0 1 2 3 4; do for w in mdoc fib80000; do for i in 0 1 2 3; do
      v=${V[$(( (i + round) % 4 ))]}
      envs=(JOLT_BENCH_THREADS=1 JOLT_BENCH_WORKLOAD=$w AKITA_ZK_SALT_LOG=1)
      if [ "$v" = clear ]; then bin=clear; envs+=(JOLT_AKITA_SCHEDULE_DIR=$P/bundle-salt-lhl)
      else bin=salt-zk; envs+=(AKITA_ZK_SALT=$v JOLT_AKITA_SCHEDULE_DIR=$P/bundle-salt-$v JOLT_ZK_CUT=3); fi
      one "$w-$v-r$round.log" "$bin" "${envs[@]}"
    done; done; done ;;
  *) echo "usage: $0 mdoc|mldsa|salt" >&2; exit 2 ;;
esac
echo "DONE $1 $(date)"
