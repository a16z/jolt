#!/bin/bash
# Build one set of benchmarks into $WB_OUT/bin.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"

if (( $# > 1 )); then echo "usage: $0 jolt|aerie" >&2; exit 2; fi
case ${1:-jolt} in
  jolt)
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$JOLT/target}
    cargo build --locked --release -p jolt --bin jolt
    cp "$CARGO_TARGET_DIR/release/jolt" "$BIN/jolt"
    build_test clear akita_zk_e2e -p jolt-prover --features akita,prover-fixtures --test akita_zk_e2e
    build_test zk akita_zk_e2e -p jolt-prover --features akita,zk,prover-fixtures --test akita_zk_e2e
    cargo build --locked --release -p jolt-akita --features zk --bin gen_zk_schedules
    cp "$CARGO_TARGET_DIR/release/gen_zk_schedules" "$BIN/gen_zk_schedules"
    git rev-parse HEAD > "$BIN/jolt.rev"
    ;;
  aerie)
    cd "${AERIE_DIR:?set AERIE_DIR to the Aerie checkout}"
    require_revision . ec0b80c
    export CARGO_TARGET_DIR="$WB_OUT/aerie-target"
    build_test aerie-bench aerie_prover -p aerie-prover --tests --features pcs-bench
    git rev-parse HEAD > "$BIN/aerie.rev"
    ;;
  *) echo "usage: $0 jolt|aerie" >&2; exit 2 ;;
esac
(cd "$BIN" && find . -type f ! -name SHA256 -exec shasum -a 256 {} + | sort) > "$WB_OUT/checksums"
mv "$WB_OUT/checksums" "$BIN/SHA256"
