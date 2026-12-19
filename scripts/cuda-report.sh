#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Linux ]]; then
  echo "error: the CUDA report runs on Linux only" >&2
  exit 1
fi
export CARGO_TERM_COLOR=never

root="$(git rev-parse --show-toplevel)"
cd "$root"
commit="$(git rev-parse HEAD)"
dirty=""
# The GPU tests build the field crates and include Metal's test vectors, so
# any tracked change counts.
if ! git diff --quiet HEAD ||
  [[ -n "$(git ls-files --others --exclude-standard crates/jolt-cuda crates/jolt-cuda-build crates/jolt-kernels-cuda crates/jolt-prover scripts/cuda-e2e.sh)" ]]; then
  dirty=" (uncommitted changes)"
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
compiler="${NVCC:-${CUDA_PATH:+$CUDA_PATH/bin/}nvcc}"
if ! command -v "$compiler" >/dev/null; then
  nvcc="not found"
elif version="$("$compiler" --version 2>&1)"; then
  nvcc="$(sed -n 's/^Cuda compilation tools, //p' <<<"$version")"
else
  nvcc="nvcc --version failed (exit $?)"
fi

echo "### jolt-cuda GPU report"
echo
echo "- commit: \`$commit\`$dirty"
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

echo
echo "#### Launch latency"
echo
echo '```'
cargo run --quiet -p jolt-cuda --features gpu-tests --example launch_latency
echo '```'

log="$(mktemp)"
trap 'rm -f "$log"' EXIT
# Each test process owns CUDA contexts on the same GPU. CPU-count
# concurrency can exhaust device memory on many-core hosts.
export NEXTEST_TEST_THREADS="${NEXTEST_TEST_THREADS:-4}"
nextest=(cargo nextest run -p jolt-cuda -p jolt-kernels-cuda --features "gpu-tests,cuda" --cargo-quiet --no-fail-fast)
gpu='test(/(^|::)gpu::/)'
echo
echo "#### GPU tests"
echo
echo '```'
if ! "${nextest[@]}" -E "$gpu" >"$log" 2>&1; then
  cat "$log"
  echo '```'
  exit 1
fi
grep -E '^ +(PASS|Summary) ' "$log" || cat "$log"
for mode in zk akita field-inline; do
  echo "Kernel overlay ($mode)"
  if ! cargo nextest run -p jolt-kernels-cuda --features "cuda,$mode" --cargo-quiet -E "$gpu" >"$log" 2>&1; then
    cat "$log"
    echo '```'
    exit 1
  fi
  grep -E '^ +(PASS|Summary) ' "$log" || cat "$log"
done
echo '```'

echo
echo "#### End-to-end proofs"
echo
echo '```'
if ! scripts/cuda-e2e.sh >"$log" 2>&1; then
  cat "$log"
  echo '```'
  exit 1
fi
cat "$log"
echo '```'

echo
echo "#### Compute Sanitizer"
echo
echo '```'
sanitizer="${CUDA_PATH:+$CUDA_PATH/bin/}compute-sanitizer"
"$sanitizer" --version
status=0
sanitize() {
  local tool="$1" filter="$2" attempt rc start
  shift 2
  for attempt in 1 2; do
    rc=0
    start=$SECONDS
    # Compute Sanitizer can crash inside its own library and kill a test
    # process without reporting an error, so each test gets one retry. A
    # reported error still makes the sanitizer exit 86.
    "$sanitizer" --tool "$tool" --target-processes all --error-exitcode 86 "$@" \
      "${nextest[@]}" -E "$filter" --test-threads 1 --retries 1 >"$log" 2>&1 || rc=$?
    # The compute-sanitizer process itself sometimes dies of SIGSEGV (exit
    # 139) about a second after launch, before it reports anything or any
    # test finishes. Only that crash reruns the pass, once.
    if ((attempt == 2 || rc != 139 || SECONDS - start > 10)) ||
      (($(grep -c '^=========' "$log") > 1)) || grep -qE '\[ *[0-9.]+s\]' "$log"; then
      break
    fi
    cat "$log"
    echo "compute-sanitizer crashed at startup; rerunning $tool once"
  done
  if ((rc == 0)); then
    grep -E 'Summary |SUMMARY: |FLAKY |TRY [0-9]+ ' "$log" || cat "$log"
  else
    cat "$log"
    status=1
  fi
}
# memcheck reports a driver call that fails as an error. This test makes
# cuModuleGetFunction fail on purpose, so it runs apart, without that report.
refused='test(=gpu::launch::missing_symbol_fails_during_setup)'
echo memcheck
sanitize memcheck "$gpu and not $refused" --track-stream-ordered-races all
echo "memcheck without API errors, for the refused lookup"
sanitize memcheck "$refused" --track-stream-ordered-races all --report-api-errors no
for tool in racecheck initcheck synccheck; do
  echo "$tool"
  sanitize "$tool" "$gpu"
done
# The sanitizer runs above exercise the overlay over BN254.
nextest=(cargo nextest run -p jolt-kernels-cuda --features "cuda,akita" --cargo-quiet --no-fail-fast)
echo "memcheck (akita)"
sanitize memcheck "$gpu" --track-stream-ordered-races all
for tool in racecheck initcheck synccheck; do
  echo "$tool (akita)"
  sanitize "$tool" "$gpu"
done
echo '```'
exit "$status"
