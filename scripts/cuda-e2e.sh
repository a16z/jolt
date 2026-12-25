#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

case "$*" in
  "") test_name=strict_one_device; ignored=default ;;
  --two-devices) test_name=strict_two_devices; ignored=only ;;
  *) echo "usage: $0 [--two-devices]" >&2; exit 2 ;;
esac

cargo build --quiet --locked -p jolt --bin jolt
export JOLT_PATH
JOLT_PATH="$(realpath "${CARGO_TARGET_DIR:-target}/debug/jolt")"
for features in cuda cuda,zk cuda,akita cuda,field-inline; do
  echo "Strict CUDA proofs ($features)"
  cargo nextest run --locked -p jolt-prover --cargo-quiet --test e2e_matrix \
    --features "prover-fixtures,$features" --run-ignored "$ignored" \
    -E "test(=matrix::gpu::$test_name)" --no-tests fail
done
if [[ -z "$*" ]]; then
  echo "Profiler GPU tests"
  cargo nextest run --locked -p jolt-prover --cargo-quiet --test profiling_smoke \
    --features "profiling,cuda" -E 'test(/^gpu::/)' --no-tests fail
fi
