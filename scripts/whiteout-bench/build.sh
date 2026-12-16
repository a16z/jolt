#!/bin/bash
# Build the benchmark binaries into $WB_OUT/bin.
# Usage: build.sh [jolt] [salt] [aerie]      (default: jolt)
#   jolt   jolt CLI, clear and Whiteout benchmark binaries, schedule generator
#   salt   the same benchmark and generator with Akita's benchmark-only salt modes
#          (Akita branch whiteout/salt-modes, cloned into $WB_OUT/akita-salt
#          unless AKITA_SALT_DIR names a checkout)
#   aerie  Aerie's Falcon aggregation benchmark (needs AERIE_DIR: a checkout of
#          a16z/aerie at branch quang/whiteout-zk-tuning)
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$JOLT"
TARGET=${CARGO_TARGET_DIR:-$JOLT/target}
SALT_REV=ffa7815566f3043c3438b571c1682d4ce6139a07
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
  local akita=${AKITA_SALT_DIR:-$WB_OUT/akita-salt}
  [ -d "$akita/.git" ] || git clone -q https://github.com/LayerZero-Labs/akita.git "$akita"
  git -C "$akita" cat-file -e "$SALT_REV^{commit}" 2>/dev/null \
    || git -C "$akita" fetch -q origin whiteout/salt-modes
  git -C "$akita" checkout -q --detach "$SALT_REV"
  # Patch every Akita crate in Jolt's lockfile to the salt-mode checkout.
  python3 - "$akita" > "$WB_OUT/salt-patch.toml" <<'PY'
import re, sys
akita = sys.argv[1]
lock = open("Cargo.lock").read()
names = sorted(set(re.findall(
    r'name = "([^"]+)"\nversion = "[^"]+"\nsource = "git\+https://github\.com/LayerZero-Labs/akita\.git', lock)))
print('[patch."https://github.com/LayerZero-Labs/akita.git"]')
for n in names:
    print(f'{n} = {{ path = "{akita}/crates/{n}" }}')
PY
  e2e salt-zk akita,zk,prover-fixtures --config "$WB_OUT/salt-patch.toml"
  cargo --config "$WB_OUT/salt-patch.toml" build --release -p jolt-akita --features zk --bin gen_zk_schedules
  cp "$TARGET/release/gen_zk_schedules" "$BIN/salt-gen"
  git checkout -q -- Cargo.lock  # the patch rewrites the lockfile
}

build_aerie() {
  : "${AERIE_DIR:?set AERIE_DIR to a checkout of a16z/aerie (branch quang/whiteout-zk-tuning)}"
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
