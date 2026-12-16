#!/bin/bash
# Jolt without and with Whiteout on Fibonacci guests (the Jolt table of the paper).
# Each round runs four variants in rotating order: clear, Whiteout at cut level 3,
# the same with the setup scan offloaded, and Whiteout at cut level 2.
# Usage: run_jolt.sh smoke|t1|t16
#   smoke  one proof of each variant at 2^20 and two at 2^24, 16 threads
#   t1     one thread: 5 rounds at 2^20, 3 at 2^22 and 2^24
#   t16    16 threads: 3 rounds at 2^20, 2 at 2^22 and 2^24 (each run waits
#          for the load to drop below 4)
# Logs: $WB_OUT/results/jolt/t<threads>-<workload>-<variant>-r<round>.log.
# Summarize with sum_jolt.py $WB_OUT/results/jolt.
set -uo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"
S=$JOLT/crates/jolt-akita/schedules
V=(clear k3 k3off k2)
one() { # THREADS WORKLOAD VARIANT PROVE_ITERS VERIFY_ITERS LOG
  local envs=(JOLT_AKITA_SCHEDULE_DIR=$S) bin before rc
  case $3 in
    clear) bin=clear ;;
    k3) bin=zk; envs+=(JOLT_ZK_CUT=3) ;;
    k3off) bin=zk; envs+=(JOLT_ZK_CUT=3 JOLT_ZK_OFFLOAD_TAIL=1) ;;
    k2) bin=zk; envs+=(JOLT_ZK_CUT=2) ;;
  esac
  before=$(load)
  env "${envs[@]}" JOLT_BENCH_THREADS=$1 JOLT_BENCH_WORKLOAD=$2 \
    JOLT_BENCH_PROVE_ITERS=$4 JOLT_BENCH_VERIFY_ITERS=$5 \
    "$BIN/$bin" --exact benchmark::clear_vs_akita_zk --ignored --nocapture > "$6" 2>&1
  rc=$?
  grep -q "test result: ok" "$6" || rc=${rc/#0/99}
  echo "$(date +%T) t=$1 $2 $3 exit=$rc load_before=$before load_after=$(load) -> $(basename "$6")"
}
run() { # THREADS WORKLOAD ROUNDS PROVE_ITERS VERIFY_ITERS
  local round i v
  for round in $(seq 0 $(($3 - 1))); do
    for i in 0 1 2 3; do
      v=${V[$(( (i + round) % 4 ))]}
      [ "$1" -gt 1 ] && quiet 120 4
      one "$1" "$2" "$v" "$4" "$5" "$R/t$1-$2-$v-r$round.log"
    done
  done
}
echo "START $1 $(date)"
case $1 in
  smoke) R=$WB_OUT/smoke/jolt; mkdir -p "$R"
    for v in "${V[@]}"; do one 16 fib80000 "$v" 1 1 "$R/fib80000-$v.log"; done
    for v in k2 k3off; do one 16 fib1280000 "$v" 1 1 "$R/fib1280000-$v.log"; done ;;
  t1) R=$WB_OUT/results/jolt; mkdir -p "$R"
    run 1 fib80000 5 3 11; run 1 fib320000 3 2 11; run 1 fib1280000 3 2 11 ;;
  t16) R=$WB_OUT/results/jolt; mkdir -p "$R"
    run 16 fib80000 3 3 11; run 16 fib320000 2 3 11; run 16 fib1280000 2 2 11 ;;
  *) echo "usage: $0 smoke|t1|t16" >&2; exit 2 ;;
esac
echo "DONE $1 $(date)"
