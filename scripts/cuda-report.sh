#!/usr/bin/env bash
set -euo pipefail

# Runs the jolt-cuda GPU tests (`gpu::`) on this machine and prints a Markdown
# report to paste into the PR. Until CI has a GPU runner, this report is the
# record of their results (crates/jolt-cuda/README.md).

if [[ "$(uname -s)" != Linux ]]; then
  echo "error: the CUDA report runs on Linux only" >&2
  exit 1
fi
export CARGO_TERM_COLOR=never

cd "$(git rev-parse --show-toplevel)"
dirty=""
if ! git diff --quiet HEAD -- crates/jolt-cuda Cargo.toml Cargo.lock ||
  [[ -n "$(git ls-files --others --exclude-standard crates/jolt-cuda)" ]]; then
  dirty=" (uncommitted changes in crates/jolt-cuda or the manifests)"
fi

cpu="$(awk '/^model name/ { sub(/^[^:]*:[[:space:]]*/, ""); print; exit }' /proc/cpuinfo)"
memory_gib="$(awk '/^MemTotal:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)"
os="$(sed -n 's/^PRETTY_NAME="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' /etc/os-release)"
# A failing query is recorded in the report; the probe below decides the exit.
if ! command -v nvidia-smi >/dev/null; then
  gpus="nvidia-smi not found"
elif query="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1)"; then
  gpus="$(paste -sd ';' <<<"$query" | sed 's/;/; /g')"
else
  gpus="nvidia-smi failed (exit $?): ${query%%$'\n'*}"
fi
if ! command -v nvcc >/dev/null; then
  nvcc="not found"
elif version="$(nvcc --version 2>&1)"; then
  nvcc="$(sed -n 's/^Cuda compilation tools, //p' <<<"$version")"
else
  nvcc="nvcc --version failed (exit $?)"
fi

echo "### jolt-cuda local report"
echo
echo "- commit: \`$(git rev-parse HEAD)\`$dirty"
echo "- machine: ${cpu:-unknown CPU}, $(nproc) CPUs, ${memory_gib} GiB"
echo "- OS: $os, kernel $(uname -r)"
echo "- GPUs (nvidia-smi): $gpus"
echo "- nvcc: $nvcc"
echo "- rustc: $(rustc --version)"
echo
echo "#### cuda_probe --bandwidth"
echo
echo '```'
# The probe writes its report to stdout; Cargo's diagnostics stay on stderr.
set +e
cargo run --quiet -p jolt-cuda --example cuda_probe -- --bandwidth
probe=$?
set -e
echo '```'
if [[ $probe -ne 0 ]]; then
  echo
  echo "\`cuda_probe\` exited $probe, so the GPU tests did not run."
  exit "$probe"
fi

log="$(mktemp)"
set +e
cargo nextest run -p jolt-cuda --features gpu-tests --cargo-quiet --no-fail-fast \
  -E 'test(/(^|::)gpu::/)' >"$log" 2>&1
status=$?
set -e
echo
echo "#### GPU tests"
echo
echo '```'
grep -E '^ +(PASS|FAIL|SIGABRT|SIGSEGV|TIMEOUT|Summary) ' "$log" || cat "$log"
echo '```'
rm -f "$log"
exit "$status"
