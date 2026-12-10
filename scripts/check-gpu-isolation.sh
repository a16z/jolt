#!/usr/bin/env bash
set -euo pipefail

# Keeps CUDA out of the verifier (specs/2585-cuda-scaffolding.md, invariant 2).
#
# `jolt-cuda`, `jolt-cuda-build`, `jolt-kernels-cuda` and `libloading`, through
# which `jolt-cuda` loads the driver, must not appear in the normal or build
# dependency graph of `jolt-verifier`, `jolt-algebra` or `jolt-field`, under
# any feature combination, on any target. Features are additive, so
# `--all-features` covers every combination, and `--target all` includes
# target-specific dependencies on every host. Dev-dependencies are excluded:
# verifier tests may build a prover. scripts/check-metal-isolation.sh does
# the same for Metal.
export CARGO_TERM_COLOR=never

forbidden='^(jolt-cuda|jolt-cuda-build|jolt-kernels-cuda|libloading) '

packages() {
  cargo tree --locked -p "$1" --all-features --target all -e normal,build \
    --prefix none --format '{p}' | sed 's/ (\*)$//' | sort -u
}

# Self-test: in jolt-cuda's own graph the pattern must match jolt-cuda and
# libloading. `cargo tree -p` fails if jolt-cuda is renamed, and the match
# fails if the pattern no longer names either crate, so the check below
# cannot become vacuous.
graph=$(packages jolt-cuda)
for crate in jolt-cuda libloading; do
  if ! grep -E "$forbidden" <<<"$graph" | grep -q "^$crate "; then
    echo "error: self-test failed: the pattern does not match $crate in jolt-cuda's own graph" >&2
    exit 1
  fi
done

status=0
for package in jolt-verifier jolt-algebra jolt-field; do
  graph=$(packages "$package")
  if leaked=$(grep -E "$forbidden" <<<"$graph"); then
    echo "error: $package depends on CUDA crates:" >&2
    printf '%s\n' "$leaked" >&2
    status=1
  else
    echo "$package: no CUDA dependency"
  fi
done
exit "$status"
