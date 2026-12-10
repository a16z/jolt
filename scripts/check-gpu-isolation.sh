#!/usr/bin/env bash
set -euo pipefail

# Keeps CUDA out of the verifier (specs/2585-cuda-scaffolding.md, invariant 2).
#
# No forbidden package may be reachable from a root through normal or build
# edges. The graph is resolved for the whole workspace with every member's
# features enabled together, on every target, so it also covers a consumer
# enabling a feature directly on one of the verifier's dependencies (such as
# `jolt-poly/<feature>`) and features unified across members. `libloading` is
# forbidden because `jolt-cuda` loads the driver through it. Dev-dependencies
# are excluded: verifier tests may build a prover.
# scripts/check-metal-isolation.sh does the same for Metal.
export CARGO_TERM_COLOR=never

roots=(jolt-verifier jolt-algebra jolt-field)
forbidden=(jolt-cuda jolt-cuda-build jolt-kernels-cuda libloading)

in_lockfile() {
  grep -qx "name = \"$1\"" Cargo.lock
}

tree() {
  cargo tree --locked --workspace --all-features --target all -e normal,build "$@"
}

# The packages from which `$1` is reachable, `$1` included.
dependents() {
  tree --invert "$1" --prefix none --format '{p}' | cut -d' ' -f1 | sort -u
}

cd "$(git rev-parse --show-toplevel)"

# Self-test: the roots and jolt-cuda must exist, and the walk must follow
# edges transitively, so the check below cannot pass vacuously.
for package in "${roots[@]}" jolt-cuda; do
  if ! in_lockfile "$package"; then
    echo "error: self-test failed: $package is not in Cargo.lock" >&2
    exit 1
  fi
done
if ! dependents libloading | grep -qx jolt-cuda; then
  echo "error: self-test failed: libloading is not reachable from jolt-cuda" >&2
  exit 1
fi

status=0
for crate in "${forbidden[@]}"; do
  in_lockfile "$crate" || continue
  reached=$(dependents "$crate")
  for root in "${roots[@]}"; do
    if grep -qx "$root" <<<"$reached"; then
      echo "error: $crate is reachable from $root:" >&2
      tree --invert "$crate" >&2
      status=1
    fi
  done
done
if [[ $status -eq 0 ]]; then
  echo "no CUDA dependency reachable from ${roots[*]}"
fi
exit "$status"
