#!/bin/bash
# Build the benchmark binaries into $WB_OUT/bin.
# Usage: build.sh [jolt] [salt] [aerie]      (default: jolt)
#   jolt   jolt CLI, clear and Whiteout benchmark binaries, schedule generator
#   salt   the same benchmark and generator with Akita's benchmark-only salt modes
#          (--cfg akita_bench_salt_modes, built in $TARGET/salt-modes)
#   aerie  Aerie's Falcon aggregation benchmark (needs AERIE_DIR: a checkout of
#          a16z/aerie at branch whiteout/e2e)
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"
TARGET=${CARGO_TARGET_DIR:-$JOLT/target}
exe_of() {
  python3 -c "import json,sys; print([j['executable'] for j in map(json.loads,sys.stdin) if j.get('executable')][-1])"
}
e2e() { # NAME FEATURES [cargo options before the subcommand]
  local name=$1 features=$2; shift 2
  cp "$(cargo "$@" test --release -p jolt-prover --features "$features" --test akita_zk_e2e \
    --no-run --message-format=json | exe_of)" "$BIN/$name"
}

build_jolt() {
  git rev-parse HEAD > "$BIN/jolt.rev"
  cargo build --locked --release -p jolt --bin jolt
  cp "$TARGET/release/jolt" "$BIN/jolt"
  e2e clear akita,prover-fixtures --locked
  e2e zk akita,zk,prover-fixtures --locked
  cargo build --locked --release -p jolt-akita --features zk --bin gen_zk_schedules
  cp "$TARGET/release/gen_zk_schedules" "$BIN/gen_zk_schedules"
}

build_salt() {
  # Akita compiles its benchmark-only salt modes (AKITA_ZK_SALT) only with this
  # cfg. The separate target directory keeps the main build intact.
  (
    export CARGO_TARGET_DIR=$TARGET/salt-modes RUSTFLAGS="--cfg akita_bench_salt_modes"
    e2e salt-zk akita,zk,prover-fixtures --locked
    cargo build --locked --release -p jolt-akita --features zk --bin gen_zk_schedules
    cp "$CARGO_TARGET_DIR/release/gen_zk_schedules" "$BIN/salt-gen"
  )
}

build_aerie() {
  : "${AERIE_DIR:?set AERIE_DIR to a checkout of a16z/aerie (branch whiteout/e2e)}"
  cp "$(cd "$AERIE_DIR" && cargo test --locked --release -p aerie-prover --lib --features pcs-bench \
    --no-run --message-format=json | exe_of)" "$BIN/aerie-bench"
  git -C "$AERIE_DIR" rev-parse HEAD > "$BIN/aerie.rev"
}

[ $# -eq 0 ] && set -- jolt
for part in "$@"; do
  echo "== build $part $(date +%T)"
  "build_$part"
done
shasum -a 256 "$BIN"/* | tee "$BIN/SHA256"
echo "BUILD DONE $(date +%T)"
