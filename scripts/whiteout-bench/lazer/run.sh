#!/bin/bash
# LaZer toolkit's expansion benchmark with and without zero knowledge, on one
# pinned core (the LaZer rows of the LaZer table). Linux only.
# Needs LAZER_DIR: the LaZer toolkit at commit 51baa16, built as described in
# ../README.md (TIMING flags and phase_patch.py), with its Python environment active.
#   WB_CORE  core to pin to (default 3)
set -uo pipefail
source "$(dirname "$0")/../common.sh"
: "${LAZER_DIR:?set LAZER_DIR to the LaZer toolkit checkout}"
R=$WB_OUT/results/lazer; mkdir -p "$R"; CORE=${WB_CORE:-3}
cp "$(dirname "$0")/oh_run.py" "$LAZER_DIR/python/succinct_zkp/"
cd "$LAZER_DIR/python/succinct_zkp"
export LD_LIBRARY_PATH=$LAZER_DIR PYTHONUNBUFFERED=1
for s in 4096 65536; do
  for z in 1 0; do
    echo "== expansion $s zk=$z $(date +%T) load=$(load)"
    taskset -c "$CORE" python3 oh_run.py expansion $s $z 3 > "$R/expansion-$s-zk$z.log" 2>&1; echo "   exit=$?"
  done
done
for s in 4096 65536; do  # peak memory, one repetition
  for z in 1 0; do
    /usr/bin/time -v taskset -c "$CORE" python3 oh_run.py expansion $s $z 1 > "$R/mem-$s-zk$z.log" 2>&1
  done
done
echo "LAZER DONE $(date +%T)"
