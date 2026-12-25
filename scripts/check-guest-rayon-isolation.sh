#!/usr/bin/env bash
set -euo pipefail

# Keeps rayon's thread pool out of guest verifier builds (#2018).
#
# In each guest verifier's normal dependency graph no package may enable a
# `parallel`, `rayon` or `prepared-cache` feature, and only the packages in
# `allowed` may depend on rayon. Those depend on it unconditionally, so a
# guest cannot drop them by feature selection. Each graph is resolved for a
# bare-metal and a Linux RISC-V target, the `cfg`s of no-std and std guests.
# recursion-guest is checked as the Akita and the Dory guest with every
# optional guest feature on; features are additive, so that covers the
# smaller sets the recursion host builds.
export CARGO_TERM_COLOR=never

targets=(riscv64imac-unknown-none-elf riscv64gc-unknown-linux-musl)
allowed=(jolt-optimizations)
guests=(
  "recursion-guest guest,akita,ntt-inline,field-inline-fp128,fast-alloc,hash-inlines"
  "recursion-guest guest,field-inline-bn254,fast-alloc,hash-inlines"
  "jolt-akita-recursion-guest guest"
  "jolt-akita-external-guest guest"
  "jolt-akita-advice-guest guest"
)
forbidden='\[([^]]*,)?(parallel|rayon|prepared-cache)(,[^]]*)?\]$'

tree() {
  cargo tree --locked -e normal --prefix none "$@"
}

# One line per package in the graph: "<name> <version> ... [<features>]".
graph() {
  tree --format '{p} [{f}]' "$@" | sed 's/ (\*)$//' | sort -u
}

# The names of the packages that depend directly on package `$1`.
dependents() {
  local package=$1
  shift
  tree --format '{p}' --invert "$package" --depth 1 "$@" |
    awk -v self="$package" '$1 != self { print $1 }' | sort -u
}

cd "$(git rev-parse --show-toplevel)"

# Self-test, through the detection the checks below use: the prover enables
# jolt-dory's `parallel` and jolt-dory then depends on rayon, so a pattern or
# query that stops matching fails here instead of passing vacuously.
prover=$(graph -p jolt-prover)
if ! grep -E '^jolt-dory ' <<<"$prover" | grep -Eq "$forbidden"; then
  echo "error: self-test failed: jolt-dory's parallel feature not found in jolt-prover's graph" >&2
  exit 1
fi
if ! dependents rayon -p jolt-prover | grep -qx jolt-dory; then
  echo "error: self-test failed: jolt-dory not found among rayon's dependents in jolt-prover's graph" >&2
  exit 1
fi

status=0
for target in "${targets[@]}"; do
  for guest in "${guests[@]}"; do
    read -r package features <<<"$guest"
    selection=(-p "$package" --features "$features" --target "$target")
    label="$package ($features, $target)"
    resolved=$(graph "${selection[@]}")
    if leaked=$(grep -E "$forbidden" <<<"$resolved"); then
      echo "error: $label enables parallel features:" >&2
      printf '%s\n' "$leaked" >&2
      status=1
    fi
    for pool in rayon rayon-core; do
      if ! grep -q "^$pool " <<<"$resolved"; then
        continue
      fi
      # A standalone assignment, so that `set -e` sees a failing `cargo tree`.
      parents=$(dependents "$pool" "${selection[@]}")
      while IFS= read -r dependent; do
        if [[ -z $dependent || ($pool == rayon-core && $dependent == rayon) ]]; then
          continue
        fi
        if ! printf '%s\n' "${allowed[@]}" | grep -qx "$dependent"; then
          echo "error: $label: $dependent depends on $pool" >&2
          status=1
        fi
      done <<<"$parents"
    done
  done
done
if [[ $status -eq 0 ]]; then
  echo "guest verifiers: no parallel feature; rayon only through ${allowed[*]}"
fi
exit "$status"
