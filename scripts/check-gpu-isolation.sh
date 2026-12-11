#!/usr/bin/env bash
set -euo pipefail
shopt -s inherit_errexit

# Keeps CUDA out of the verifier (specs/2585-cuda-scaffolding.md, invariant 2).
#
# No forbidden package may be reachable from a root through normal or build
# edges. The graph is resolved for the whole workspace with every member's
# features enabled together, on every target, so it also covers a consumer
# enabling a feature directly on one of the verifier's dependencies (such as
# `jolt-poly/<feature>`) and features unified across members. `libloading` is
# forbidden because `jolt-cuda` loads the driver through it. Dev-dependencies
# are excluded: verifier tests may build a prover. Each version of a
# forbidden package in Cargo.lock is checked by its package ID.
export CARGO_TERM_COLOR=never

roots=(jolt-verifier jolt-algebra jolt-field)
forbidden=(jolt-cuda jolt-cuda-build jolt-kernels-cuda libloading)

in_lockfile() {
  grep -qx "name = \"$1\"" Cargo.lock
}

# `name@version` for each version of package `$1` in Cargo.lock.
package_ids() {
  awk -v name="$1" '$0 == "name = \"" name "\"" {
    getline
    gsub(/^version = "|"$/, "")
    print name "@" $0
  }' Cargo.lock
}

tree() {
  cargo tree --locked --workspace --all-features --target all -e normal,build "$@"
}

cd "$(git rev-parse --show-toplevel)"

# One line per forbidden package ID and package it is reachable from, the
# package itself included: "<id> <package>".
reach=$(
  for crate in "${forbidden[@]}"; do
    for id in $(package_ids "$crate"); do
      tree --invert "$id" --prefix none --format '{p}' | cut -d' ' -f1 | sort -u |
        sed "s/^/$id /"
    done
  done
)

# The forbidden package IDs reachable from package `$1`.
reached_from() {
  awk -v package="$1" '$2 == package { print $1 }' <<<"$reach"
}

# Self-test, through the detection the check below uses: the roots must be in
# Cargo.lock, and jolt-cuda must be found to reach libloading, so neither a
# misnamed root nor a filter that matches nothing lets the check pass.
for package in "${roots[@]}"; do
  if ! in_lockfile "$package"; then
    echo "error: self-test failed: $package is not in Cargo.lock" >&2
    exit 1
  fi
done
if ! reached_from jolt-cuda | grep -q '^libloading@'; then
  echo "error: self-test failed: libloading is not found reachable from jolt-cuda" >&2
  exit 1
fi

status=0
for root in "${roots[@]}"; do
  for id in $(reached_from "$root"); do
    echo "error: $id is reachable from $root:" >&2
    tree --invert "$id" >&2
    status=1
  done
done
if [[ $status -eq 0 ]]; then
  echo "no CUDA dependency reachable from ${roots[*]}"
fi
exit "$status"
