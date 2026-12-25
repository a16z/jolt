#!/bin/bash
# Timed runs with the bundles from prep_mdoc.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"
case ${1:-} in
  mdoc) workloads=(mdoc) ;;
  mldsa) workloads=(mdoc_mldsa mdoc_mldsa_plain) ;;
  *) echo "usage: $0 mdoc|mldsa" >&2; exit 2 ;;
esac
R=$WB_OUT/results/$1
mkdir -p "$R"
variants=(clear k3 k2)
for w in "${workloads[@]}"; do
  for th in 1 16; do
    for round in 0 1 2 3 4; do
      for i in 0 1 2; do
        v=${variants[$(( (i + round) % 3 ))]}
        log=$R/t$th-$w-$v-r$round.log
        settings=(JOLT_AKITA_SCHEDULE_DIR="$WB_OUT/prep/bundle-$w" JOLT_BENCH_THREADS="$th"
          JOLT_BENCH_WORKLOAD="$w" JOLT_BENCH_PROVE_ITERS=3 JOLT_BENCH_VERIFY_ITERS=11)
        echo "$(date +%T) $log load=$(load)"
        if [[ $v == clear ]]; then
          benchmark "$log" clear "${settings[@]}"
        else
          benchmark "$log" zk "${settings[@]}" JOLT_ZK_CUT="${v#k}"
        fi
      done
    done
  done
done
