#!/bin/bash
# Aerie's Falcon-512 aggregation without and with Whiteout, 1,024 to 65,536
# signatures, 16 threads (the Aerie table of the paper). Whiteout runs five
# rounds and clear three. Needs AERIE_DIR and build.sh aerie.
# Logs: $WB_OUT/results/aerie/<clear|zk>-512-<signatures>-r<round>.log.
# Summarize with sum_aerie.py $WB_OUT/results/aerie.
set -euo pipefail
source "$(dirname "$0")/common.sh"
: "${AERIE_DIR:?set AERIE_DIR to a checkout of a16z/aerie (ec0b80c)}"
R=$WB_OUT/results/aerie; mkdir -p "$R"; cd "$AERIE_DIR"
require_revision . ec0b80c
if [ "$(uname)" = Darwin ]; then TIME=(/usr/bin/time -l); else TIME=(/usr/bin/time -v); fi
for round in 0 1 2 3 4; do
  s=0
  for size in 1024 2048 4096 8192 16384 32768 65536; do
    for i in 0 1; do
      if [ $(( (i + round + s) % 2 )) = 0 ]; then k=clear; else k=zk; fi
      [ $k = clear ] && [ "$round" -ge 3 ] && continue
      log=$R/$k-512-$size-r$round.log; before=$(load); rc=0
      AERIE_AGGREGATE_CASE=$k:512:$size "${TIME[@]}" "$BIN/aerie-bench" --ignored --exact \
        protocol::pcs::aggregate_bench::full_aggregate_case --nocapture > "$log" 2>&1 || rc=$?
      grep -q "test result: ok. 1 passed" "$log" || rc=${rc/#0/99}
      echo "$(date +%T) round=$round $k 512 $size exit=$rc load_before=$before load_after=$(load)"
      [ "$rc" = 0 ] || { echo "ABORT: $k $size round $round failed"; exit 1; }
    done
    s=$((s + 1))
  done
done
echo "AERIE DONE $(date +%T)"
