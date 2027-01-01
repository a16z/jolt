#!/bin/bash
# Keep the historical benchmark code, guest builds and outputs together.
set -euo pipefail
source "$(dirname "$0")/common.sh"
paper=${PAPER_JOLT_DIR:?set PAPER_JOLT_DIR to a clean checkout of Jolt a065660bb}
require_revision "$paper" a065660bbb3780b71292a04c9d8520a0dbac2303
paper=$(cd "$paper" && pwd)
export WB_OUT="$WB_OUT/paper"
export CARGO_TARGET_DIR="$WB_OUT/target" TMPDIR="$WB_OUT/tmp"
mkdir -p "$TMPDIR"
cd "$paper"
scripts=$paper/scripts/whiteout-bench
case ${1:-} in
  salt)
    "$scripts/build.sh" jolt salt
    "$scripts/prep_mdoc_salt.sh"
    "$scripts/run_mdoc_salt.sh" salt
    python3 "$scripts/sum_salt.py" "$WB_OUT/results/salt"
    ;;
  prepare-toolkit)
    source_dir=${TOOLKIT_DIR:?set TOOLKIT_DIR to a LaZer checkout containing 51baa16}
    mkdir "$WB_OUT/toolkit"
    revision=$(git -C "$source_dir" rev-parse --verify '51baa16^{commit}')
    git -C "$source_dir" archive "$revision" | tar -x -C "$WB_OUT/toolkit"
    python3 "$scripts/lazer/phase_patch.py" "$WB_OUT/toolkit"
    ;;
  toolkit)
    cd "$WB_OUT/toolkit/python/succinct_zkp"
    export LD_LIBRARY_PATH="$WB_OUT/toolkit" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
    R=$WB_OUT/results/toolkit
    mkdir -p "$R"
    for size in 4096 65536; do
      for zk in 1 0; do
        run=(taskset -c "${WB_CORE:-3}" python3 "$scripts/lazer/oh_run.py" expansion "$size" "$zk")
        "${run[@]}" 3 > "$R/expansion-$size-zk$zk.log" 2>&1
        /usr/bin/time -v "${run[@]}" 1 > "$R/mem-$size-zk$zk.log" 2>&1
      done
    done
    ;;
  *) echo "usage: $0 salt|prepare-toolkit|toolkit" >&2; exit 2 ;;
esac
